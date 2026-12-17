"""Self-contained training entrypoint for the Runwu-AtomWAM World-Action Model (WAM)."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
from datetime import datetime, timedelta, timezone
import functools
import json
import logging
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import h5py
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, Sampler

from XPolicyLab.utils.process_data import decode_image_bit

from .codecs import (
    ACTIVE_ACTION_INDICES,
    GRIPPER_INDICES,
    TEXT_LAYOUT,
    LinearNormalizer,
    VLMPromptCodec,
    clean_text,
    collate_vlm,
    compose_robodojo_rgb_mosaic,
    convert_normalized_gripper_semantics,
    load_dataset_stats_from_json,
    resize_mosaic_for_vae,
    scatter_action_dims,
)
from .history import (
    HISTORY_SCHEDULE_T0_FULLRES,
    NUM_HISTORY_SLOTS,
    RAW_FPS,
    MSDenseHistorySampler,
    MSVLMHistorySampler,
    ms_history20_t0_fullres_metadata,
)
from .visual_aug import (
    TriCameraVisualAugmenter,
    apply_clip_photo_bridge_pils,
    apply_clip_photo_bridge_tensor,
    sample_clip_photo_bridge,
)
from .wam_backbone import (
    ActionPatchModel,
    VLPromptEncoder,
    VideoVAE,
    _file_sha256,
    encode_wam_batch_t0_fullres,
    read_checkpoint_config,
)

logger = logging.getLogger(__name__)

CANONICAL_GRIPPER_INDICES = (ACTIVE_ACTION_INDICES[GRIPPER_INDICES[0]], ACTIVE_ACTION_INDICES[GRIPPER_INDICES[1]])


# --------------------------------------------------------------------------- Flow-Matching scheduler & loss


class FlowMatchScheduler:
    """Rectified-flow training scheduler with shift and Bell-Shaped Mean-Normalized Timestep Weighting."""

    def __init__(
        self,
        *,
        num_train_timesteps: int = 1000,
        shift: float = 5.0,
        sigma_max: float = 1.0,
        sigma_min: float = 0.003 / 1.002,
    ) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        self.shift = float(shift)
        self.sigma_max = float(sigma_max)
        self.sigma_min = float(sigma_min)

        sigmas = torch.linspace(self.sigma_max, self.sigma_min, self.num_train_timesteps)
        sigmas = self.shift * sigmas / (1.0 + (self.shift - 1.0) * sigmas)
        self.sigmas = sigmas
        self.timesteps = self.sigmas * self.num_train_timesteps

        x = self.timesteps
        n = float(self.num_train_timesteps)
        y = torch.exp(-2.0 * ((x - n / 2.0) / n) ** 2)
        y_shifted = y - y.min()
        self.timestep_weights = y_shifted * (n / y_shifted.sum().clamp_min(1e-12))

    def sample_timesteps(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.num_train_timesteps, (batch_size,), device="cpu")
        timesteps = self.timesteps[idx].to(device=device)
        sigmas = self.sigmas[idx].to(device=device)
        weights = self.timestep_weights[idx].to(device=device)
        return timesteps, sigmas, weights

    @staticmethod
    def add_noise(clean: torch.Tensor, noise: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
        s = sigmas.to(device=clean.device, dtype=clean.dtype)
        while s.ndim < clean.ndim:
            s = s.unsqueeze(-1)
        return (1.0 - s) * clean + s * noise


def weighted_action_mse_per_sample(
    element_loss: torch.Tensor,
    active_dims: torch.Tensor,
    valid_steps: torch.Tensor,
    *,
    gripper_multiplier: float = 2.0,
    prefix_steps: int = 8,
    prefix_weight: float = 2.0,
) -> torch.Tensor:
    """Compute masked action MSE per sample with gripper channel and executed-prefix upweighting."""
    weights = torch.ones(element_loss.shape[-1], device=element_loss.device, dtype=element_loss.dtype)
    if gripper_multiplier != 1.0:
        for gi in CANONICAL_GRIPPER_INDICES:
            if gi < weights.shape[0]:
                weights[gi] = float(gripper_multiplier)
    denom_dims = active_dims.sum(dim=1).clamp_min(1.0)[:, None]
    per_step = (element_loss * active_dims[:, None] * weights).sum(dim=2) / denom_dims

    step_weights = valid_steps
    if prefix_steps > 0 and prefix_weight != 1.0:
        h = int(per_step.shape[1])
        sw = torch.ones(h, device=per_step.device, dtype=per_step.dtype)
        sw[: min(int(prefix_steps), h)] = float(prefix_weight)
        step_weights = valid_steps * sw[None, :]
    return (per_step * step_weights).sum(dim=1) / step_weights.sum(dim=1).clamp_min(1.0)


def compute_flow_matching_loss(
    *,
    model: nn.Module,
    scheduler: FlowMatchScheduler,
    encoded: dict[str, torch.Tensor],
    action_dim_is_pad: torch.Tensor,
    action_is_pad: torch.Tensor,
    video_loss_weight: float = 1.0,
    action_loss_weight: float = 1.0,
    gripper_loss_multiplier: float = 2.0,
    prefix_steps: int = 8,
    prefix_weight: float = 2.0,
    bsmntw_enabled: bool = True,
) -> dict[str, torch.Tensor]:
    target = encoded["target"]
    action = encoded["action"]
    device = target.device

    timestep, sigmas, weights = scheduler.sample_timesteps(target.shape[0], device=device)
    image_noise = torch.randn_like(target)
    action_noise = torch.randn_like(action)
    noisy_image = scheduler.add_noise(target, image_noise, sigmas)
    noisy_action = scheduler.add_noise(action, action_noise, sigmas)

    pred_image, pred_action = model(
        reference=encoded["reference"],
        noisy_image=noisy_image,
        noisy_action=noisy_action,
        context=encoded["context"],
        text_mask=encoded["text_mask"],
        state=encoded["state"],
        timestep=timestep.to(dtype=target.dtype),
        reference_ids=encoded["reference_ids"],
        target_ids=encoded["target_ids"],
        condition_mask=encoded["condition_mask"],
    )

    video_per_sample = (
        F.mse_loss(pred_image.float(), (image_noise - target).float(), reduction="none")
        .flatten(1)
        .mean(dim=1)
    )
    elem_action = F.mse_loss(pred_action.float(), (action_noise - action).float(), reduction="none")
    active_dims = (~action_dim_is_pad).to(device=device, dtype=elem_action.dtype)
    valid_steps = (~action_is_pad).to(device=device, dtype=elem_action.dtype)
    action_per_sample = weighted_action_mse_per_sample(
        elem_action,
        active_dims,
        valid_steps,
        gripper_multiplier=gripper_loss_multiplier,
        prefix_steps=prefix_steps,
        prefix_weight=prefix_weight,
    )

    sample_weights = weights.to(dtype=video_per_sample.dtype) if bsmntw_enabled else torch.ones_like(video_per_sample)
    dynamics_loss = float(video_loss_weight) * (video_per_sample * sample_weights).mean()
    action_loss = float(action_loss_weight) * (action_per_sample * sample_weights).mean()
    total_loss = dynamics_loss + action_loss
    if not torch.isfinite(total_loss):
        raise FloatingPointError("Non-finite Flow-Matching loss encountered")
    return {
        "total_loss": total_loss,
        "dynamics_loss": dynamics_loss,
        "action_loss": action_loss,
    }


# --------------------------------------------------------------------------- FP32 EMA & optimizer helpers


def _is_dtensor(tensor: torch.Tensor) -> bool:
    try:
        from torch.distributed.tensor import DTensor
    except Exception:
        return False
    return isinstance(tensor, DTensor)


class FP32EMA:
    """Maintains an FP32 CPU exponential moving average over plain or FSDP2-sharded model weights."""

    def __init__(
        self,
        state_dict: dict[str, torch.Tensor],
        *,
        decay: float = 0.999,
        frozen_keys: Sequence[str] = (),
    ) -> None:
        self.decay = float(decay)
        self.frozen_keys: frozenset[str] = frozenset(frozen_keys)
        self.shadow: dict[str, torch.Tensor] = {}
        self._dtensor_meta: dict[str, tuple[Any, Any]] = {}
        for k, v in state_dict.items():
            if _is_dtensor(v):
                self._dtensor_meta[k] = (v.device_mesh, v.placements)
                local = v.to_local()
                self.shadow[k] = local.detach().to(device="cpu", dtype=torch.float32).clone()
            else:
                self.shadow[k] = v.detach().to(device="cpu", dtype=torch.float32).clone()

    @torch.no_grad()
    def update(self, state_dict: dict[str, torch.Tensor]) -> None:
        d = self.decay
        one_minus_d = 1.0 - d
        for k, shadow_tensor in self.shadow.items():
            if k in self.frozen_keys:
                continue
            raw = state_dict[k]
            if _is_dtensor(raw):
                raw = raw.to_local()
            cur = raw.detach().to(device="cpu", dtype=torch.float32)
            shadow_tensor.mul_(d).add_(cur, alpha=one_minus_d)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.contiguous().clone() for k, v in self.shadow.items()}

    @torch.no_grad()
    def full_state_dict(
        self,
        device: torch.device | None = None,
        *,
        rank: int = 0,
    ) -> dict[str, torch.Tensor] | None:
        """Gather FSDP2-sharded EMA tensors onto rank 0 one parameter at a time (all ranks must call)."""
        if not self._dtensor_meta:
            return self.state_dict() if rank == 0 else None

        from torch.distributed.tensor import DTensor

        out: dict[str, torch.Tensor] | None = {} if rank == 0 else None
        for k, shadow_tensor in self.shadow.items():
            if k in self._dtensor_meta:
                mesh, placements = self._dtensor_meta[k]
                local_dev = shadow_tensor.to(device=device, dtype=torch.float32)
                full = DTensor.from_local(local_dev, mesh, placements).full_tensor()
                if out is not None:
                    out[k] = full.detach().to(device="cpu", dtype=torch.float32).contiguous()
                del local_dev, full
            elif out is not None:
                out[k] = shadow_tensor.contiguous().clone()
        return out


class _CPUOffloadFP32AdamW:
    """Single-GPU memory saver: GPU BF16 compute weights + CPU FP32 master weights and AdamW states."""

    def __init__(
        self,
        named_fp32_params: Sequence[tuple[str, nn.Parameter]],
        *,
        lr: float,
        weight_decay: float,
        cpu_threads: int = 8,
    ) -> None:
        self.pairs: list[tuple[str, nn.Parameter, nn.Parameter]] = []
        masters: list[nn.Parameter] = []
        for name, p_model in named_fp32_params:
            p_cpu = nn.Parameter(p_model.detach().to(device="cpu", dtype=torch.float32).clone())
            self.pairs.append((name, p_model, p_cpu))
            masters.append(p_cpu)
        self.optimizer = torch.optim.AdamW(
            [{"params": masters, "lr": float(lr), "weight_decay": float(weight_decay)}]
        )
        self.cpu_threads = max(1, min(int(cpu_threads), os.cpu_count() or 1))

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.optimizer.param_groups

    def zero_grad(self) -> None:
        for _, p_gpu, p_cpu in self.pairs:
            p_gpu.grad = None
            p_cpu.grad = None

    @torch.no_grad()
    def step(self, grad_scale: float = 1.0) -> None:
        for _, p_gpu, p_cpu in self.pairs:
            if p_gpu.grad is None:
                p_cpu.grad = None
                continue
            g = p_gpu.grad.detach()
            if grad_scale < 1.0:
                g = g.float().mul_(grad_scale)
            p_cpu.grad = g.to(device="cpu", dtype=torch.float32)
            p_gpu.grad = None
        prev_threads = torch.get_num_threads()
        try:
            if prev_threads < self.cpu_threads:
                torch.set_num_threads(self.cpu_threads)
            self.optimizer.step()
        finally:
            if torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)
        for _, p_gpu, p_cpu in self.pairs:
            p_cpu.grad = None
            p_gpu.data.copy_(p_cpu.detach().to(device=p_gpu.device, dtype=p_gpu.dtype, non_blocking=True))

    def master_state_dict(self, base_cpu_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        state = dict(base_cpu_state)
        for name, _, p_cpu in self.pairs:
            state[name] = p_cpu.detach()
        return state


# --------------------------------------------------------------------------- MS-History-20 HDF5 dataset


class WAMDataset(Dataset):
    """HDF5 window dataset for Runwu-AtomWAM, decoding strictly via `decode_image_bit`."""

    def __init__(
        self,
        index_path: str | Path,
        stats_path: str | Path,
        vlm_codec: VLMPromptCodec,
        *,
        video_size: tuple[int, int] = (320, 288),
        vl_image_size: tuple[int, int] = (448, 448),
        action_horizon: int = 16,
        ms_no_history_prob: float = 0.02,
        ms_slot_dropout_prob: float = 0.10,
        slot0_dropout_prob: float = 0.0,
        slot0_max_jitter_frames: int = 0,
        vlm_history_jitter: int = 1,
        handle_cache_size: int = 64,
        visual_augmenter: TriCameraVisualAugmenter | None = None,
        visual_aug_prob: float = 0.0,
        photo_aug_prob: float = 0.0,
    ) -> None:
        idx_obj = torch.load(Path(index_path), map_location="cpu", weights_only=False)
        self.episodes: list[dict[str, Any]] = list(idx_obj["episodes"])
        self.states: torch.Tensor = idx_obj["states"].float()
        self.actions: torch.Tensor = idx_obj["actions"].float()
        self.windows: np.ndarray = np.asarray(idx_obj["windows"], dtype=np.int64)
        self.video_size = (int(video_size[0]), int(video_size[1]))
        self.vl_image_size = (int(vl_image_size[0]), int(vl_image_size[1]))
        self.action_horizon = int(action_horizon)
        self.handle_cache_size = int(handle_cache_size)

        stats = load_dataset_stats_from_json(stats_path)
        self.normalizer = LinearNormalizer(stats=stats, default_mode="z-score")
        self.history_sampler = MSDenseHistorySampler(
            fps=RAW_FPS,
            slot_dropout_prob=ms_slot_dropout_prob,
            slot0_dropout_prob=slot0_dropout_prob,
            no_history_prob=ms_no_history_prob,
            slot0_max_jitter_frames=slot0_max_jitter_frames,
            random_num_slots=False,
            deterministic=False,
        )
        self.vl_history = MSVLMHistorySampler(
            fps=RAW_FPS,
            jitter_frames=int(vlm_history_jitter),
            image_size=self.vl_image_size,
            pool=(4, 4),
        )
        self.vlm_codec = vlm_codec
        self.visual_augmenter = visual_augmenter
        self.visual_aug_prob = float(visual_aug_prob)
        self.photo_aug_prob = float(photo_aug_prob)
        self._handles: OrderedDict[str, h5py.File] = OrderedDict()
        self._owner_pid: int | None = None

    def __len__(self) -> int:
        return int(len(self.windows))

    def _get_handle(self, path: str) -> h5py.File:
        pid = os.getpid()
        if self._owner_pid != pid:
            self._handles = OrderedDict()
            self._owner_pid = pid
        fh = self._handles.get(path)
        if fh is None:
            fh = h5py.File(path, "r")
            self._handles[path] = fh
            while len(self._handles) > self.handle_cache_size:
                _, old = self._handles.popitem(last=False)
                try:
                    old.close()
                except Exception:
                    pass
        else:
            self._handles.move_to_end(path)
        return fh

    def close(self) -> None:
        for fh in self._handles.values():
            try:
                fh.close()
            except Exception:
                pass
        self._handles.clear()

    def _read_rgb_mosaic(self, handle: h5py.File, cam_keys: Sequence[str], frame_idx: int) -> np.ndarray:
        """Decode [head, left_wrist, right_wrist] RGB frames strictly via XPolicyLab `decode_image_bit`."""
        views = [
            np.ascontiguousarray(np.asarray(decode_image_bit(handle[key][frame_idx]), dtype=np.uint8))
            for key in cam_keys
        ]
        return compose_robodojo_rgb_mosaic(views, color_order="rgb")

    def __getitem__(self, idx: int) -> dict[str, Any]:
        ep_idx, t = (int(v) for v in self.windows[idx])
        ep = self.episodes[ep_idx]
        n_frames = int(ep["n_frames"])
        cam_keys = ep["cameras"]
        handle = self._get_handle(ep["path"])
        o = int(ep["offset"])

        # Optional clip-consistent tri-camera visual + photometric augmentation
        aug_params = None
        photo_params = None
        if self.visual_augmenter is not None and (self.visual_aug_prob > 0.0 or self.photo_aug_prob > 0.0):
            rng = np.random.default_rng()
            task_tag = str(ep.get("task", "default"))
            if self.visual_aug_prob > 0.0:
                aug_params = self.visual_augmenter.sample_clip_params(task_tag, rng=rng, p=self.visual_aug_prob)
            if self.photo_aug_prob > 0.0 and task_tag not in self.visual_augmenter.exclude_tasks:
                photo_params = sample_clip_photo_bridge(rng=rng, p=self.photo_aug_prob)

        def _get_mosaic(frame_t: int) -> np.ndarray:
            m = self._read_rgb_mosaic(handle, cam_keys, frame_t)
            if aug_params is not None and self.visual_augmenter is not None:
                s14 = self.states[o + frame_t].numpy()
                m = self.visual_augmenter.apply_to_hero_top_mosaic(m, aug_params, state14=s14)
            return m

        tgt_t = min(t + self.action_horizon, n_frames - 1)
        mosaic_cur = _get_mosaic(t)
        mosaic_tgt = mosaic_cur if tgt_t == t else _get_mosaic(tgt_t)

        ref_vae = resize_mosaic_for_vae(mosaic_cur, self.video_size)
        tgt_vae = resize_mosaic_for_vae(mosaic_tgt, self.video_size)
        if photo_params is not None:
            pair_01 = apply_clip_photo_bridge_tensor(torch.stack([ref_vae, tgt_vae], dim=0), photo_params, is_mosaic=True)
            ref_vae, tgt_vae = pair_01[0], pair_01[1]
        views = torch.stack([ref_vae, tgt_vae]).unsqueeze(0) * 2.0 - 1.0  # [1, 2, 3, H, W]
        video = views.permute(0, 2, 1, 3, 4).contiguous()  # [1, 3, 2, H, W]

        h, w = self.video_size
        hist_slots = self.history_sampler.sample(t)
        hist_frames = torch.zeros(len(hist_slots), 3, h, w, dtype=torch.float32)
        hist_valid = torch.zeros(len(hist_slots), dtype=torch.bool)
        mosaic_cache: dict[int, np.ndarray] = {t: mosaic_cur, tgt_t: mosaic_tgt}
        for slot_i, ht in enumerate(hist_slots):
            if ht is None:
                continue
            m = mosaic_cache.get(ht)
            if m is None:
                m = _get_mosaic(ht)
                mosaic_cache[ht] = m
            hf = resize_mosaic_for_vae(m, self.video_size)
            if photo_params is not None:
                hf = apply_clip_photo_bridge_tensor(hf, photo_params, is_mosaic=True)
            hist_frames[slot_i] = hf
            hist_valid[slot_i] = True
        hist_frames = hist_frames * 2.0 - 1.0

        # Normalize absolute joint actions & proprio, map open_is_one -> closed_is_one, scatter to 80-D.
        hi = min(t + self.action_horizon, n_frames)
        act_raw = self.actions[o + t : o + hi].clone().float()
        sta_raw = self.states[o + t : o + hi].clone().float()
        action_is_pad = torch.zeros(self.action_horizon, dtype=torch.bool)
        n_valid = int(act_raw.shape[0])
        if n_valid < self.action_horizon:
            pad = self.action_horizon - n_valid
            action_is_pad[n_valid:] = True
            act_raw = torch.cat([act_raw, act_raw[-1:].repeat(pad, 1)], dim=0)
            sta_raw = torch.cat([sta_raw, sta_raw[-1:].repeat(pad, 1)], dim=0)
        first_invalid = max(1, n_frames - 1 - t)
        if first_invalid < self.action_horizon:
            action_is_pad[first_invalid:] = True

        act_norm = self.normalizer.normalizers["action"]["default"].forward(act_raw).float()
        sta_norm = self.normalizer.normalizers["state"]["default"].forward(sta_raw).float()
        act_norm = convert_normalized_gripper_semantics(
            act_norm,
            gripper_indices=GRIPPER_INDICES,
            source_semantics="open_is_one",
            target_semantics="closed_is_one",
        )
        sta_norm = convert_normalized_gripper_semantics(
            sta_norm,
            gripper_indices=GRIPPER_INDICES,
            source_semantics="open_is_one",
            target_semantics="closed_is_one",
        )

        action80 = scatter_action_dims(act_norm, output_dim=80, output_indices=ACTIVE_ACTION_INDICES)
        proprio80 = scatter_action_dims(sta_norm, output_dim=80, output_indices=ACTIVE_ACTION_INDICES)
        action_dim_is_pad = torch.ones(80, dtype=torch.bool)
        action_dim_is_pad[list(ACTIVE_ACTION_INDICES)] = False

        # Multi-scale VLM history + current frame + pure task instruction.
        vl_hist_imgs: list[Image.Image] = []
        for ht in self.vl_history.sample(t):
            m = mosaic_cache.get(ht)
            if m is None:
                m = _get_mosaic(ht)
                mosaic_cache[ht] = m
            vl_hist_imgs.append(Image.fromarray(m).resize(self.vl_image_size, Image.Resampling.BILINEAR))
        cur_vl_img = Image.fromarray(mosaic_cur).resize(self.vl_image_size, Image.Resampling.BILINEAR)
        if photo_params is not None:
            aug_pils = apply_clip_photo_bridge_pils([cur_vl_img, *vl_hist_imgs], photo_params, all_mosaic=True)
            cur_vl_img, vl_hist_imgs = aug_pils[0], aug_pils[1:]

        prompt = clean_text(ep["instruction"])
        vlm = self.vlm_codec.encode_sample(prompt, cur_vl_img, vl_hist_imgs, allow_cache=True)
        return {
            "video": video,
            "history_frames": hist_frames,
            "history_valid_mask": hist_valid,
            "action": action80,
            "proprio": proprio80,
            "action_is_pad": action_is_pad,
            "action_dim_is_pad": action_dim_is_pad,
            "vlm": vlm,
        }


def collate_wam_batch(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "video": torch.stack([x["video"] for x in items], dim=0),
        "history_frames": torch.stack([x["history_frames"] for x in items], dim=0),
        "history_valid_mask": torch.stack([x["history_valid_mask"] for x in items], dim=0),
        "action": torch.stack([x["action"] for x in items], dim=0),
        "proprio": torch.stack([x["proprio"] for x in items], dim=0),
        "action_is_pad": torch.stack([x["action_is_pad"] for x in items], dim=0),
        "action_dim_is_pad": torch.stack([x["action_dim_is_pad"] for x in items], dim=0),
        "vlm": collate_vlm([x["vlm"] for x in items]),
    }


class DistributedStepSampler(Sampler[int]):
    """Deterministic multi-rank sampler yielding exact `(steps * micro_per_step)` indices per rank."""

    def __init__(
        self,
        dataset_len: int,
        *,
        rank: int,
        world_size: int,
        total_steps: int,
        micro_per_step: int,
        seed: int = 42,
    ) -> None:
        self.dataset_len = int(dataset_len)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.total_steps = int(total_steps)
        self.micro_per_step = int(micro_per_step)
        self.seed = int(seed)

    def __len__(self) -> int:
        return max(0, self.total_steps * self.micro_per_step)

    def __iter__(self):
        global_batch = self.world_size * self.micro_per_step
        cur_epoch = -1
        perm = None
        for step in range(self.total_steps):
            base_pos = step * global_batch
            for m in range(self.micro_per_step):
                pos = base_pos + m * self.world_size + self.rank
                ep, rem = divmod(pos, self.dataset_len)
                if ep != cur_epoch:
                    cur_epoch = ep
                    perm = np.random.default_rng(self.seed + ep).permutation(self.dataset_len)
                yield int(perm[rem])


# --------------------------------------------------------------------------- export


def export_wam_bundle(
    *,
    output_dir: Path,
    dit_ema_state: dict[str, torch.Tensor],
    dit_config: dict[str, Any],
    qwen_lora_ema_state: dict[str, torch.Tensor],
    stats_path: Path,
    base_meta: dict[str, Any] | None = None,
    lora_rank: int = 64,
    lora_alpha: float = 128.0,
    video_size: tuple[int, int] = (320, 288),
    vl_image_size: tuple[int, int] = (448, 448),
    step: int = 0,
) -> Path:
    """Export an inference-ready WAM bundle (`model.pt`, `awomo_config.json`, `dataset_stats.json`, `SHA256SUMS`)."""
    out_dir = Path(output_dir).expanduser().resolve()
    tmp_dir = out_dir.with_name(f"{out_dir.name}.partial.{os.getpid()}")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "dit": {k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in dit_ema_state.items()},
        "dit_config": dict(dit_config),
        "qwen_lora": {
            k: v.detach().to(device="cpu", dtype=torch.float32).contiguous() for k, v in qwen_lora_ema_state.items()
        },
    }
    torch.save(payload, tmp_dir / "model.pt")
    shutil.copyfile(Path(stats_path), tmp_dir / "dataset_stats.json")

    config: dict[str, Any] = {
        "model_type": "runwu-atomwam-sft",
        "format_version": 1,
        "artifact_kind": "sft",
        "weights": "ema",
        "parameter_dtype": "float32",
        "action_dim": 80,
        "state_dim": 80,
        "action_horizon": 16,
        "action_indices": list(ACTIVE_ACTION_INDICES),
        "action_scale": 1.0,
        "normalization": "zscore_absolute_joint",
        "gripper_source": "open_is_one",
        "gripper_model": "closed_is_one",
        "extra_padding48": "zero_before_transformer",
        "inactive80": "sigma_initial_noise_zero_clean",
        "image_color_order": "rgb",
        "image_layout": "hero_top",
        "video_size": [int(video_size[0]), int(video_size[1])],
        "vl_image_size": [int(vl_image_size[0]), int(vl_image_size[1])],
        "vl_text_layout": TEXT_LAYOUT,
        "history_slots": NUM_HISTORY_SLOTS,
        "history_schedule": HISTORY_SCHEDULE_T0_FULLRES,
        "ms_history20": ms_history20_t0_fullres_metadata(video_size=video_size),
        "condition_layers": list((base_meta or {}).get("condition_layers", (9, 18, 27))),
        "summary_layers": list((base_meta or {}).get("summary_layers", (18, 27, 36))),
        "vl_lora": {"rank": int(lora_rank), "alpha": int(lora_alpha)},
        "scheduler": {"shift": 5, "num_inference_steps": 10},
        "base_models": {
            "qwen3_vl": {"repo_id": "Qwen/Qwen3-VL-4B-Instruct"},
            "flux2": {"repo_id": "black-forest-labs/FLUX.2-klein-base-4B"},
        },
        "training_step": int(step),
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (tmp_dir / "awomo_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    names = ("awomo_config.json", "dataset_stats.json", "model.pt")
    sums = "".join(f"{_file_sha256(tmp_dir / name)}  {name}\n" for name in names)
    (tmp_dir / "SHA256SUMS").write_text(sums, encoding="utf-8")

    # Validate integrity & `ms20_52s_t0_fullres` contract before atomic swap.
    read_checkpoint_config(tmp_dir, verify_checksums=True, require_t0_fullres=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.rename(out_dir)
    return out_dir


# --------------------------------------------------------------------------- training entrypoint


def _l2_grad_norm(parameters: Sequence[nn.Parameter]) -> float:
    total = 0.0
    for p in parameters:
        if p.grad is not None:
            g = p.grad.detach()
            if _is_dtensor(g):
                g = g.to_local()
            g_f = g.float()
            total += float((g_f * g_f).sum().item())
    return math.sqrt(total)


def _distributed_l2_grad_norm(parameters: Sequence[nn.Parameter], device: torch.device) -> float:
    """Compute exact global L2 gradient norm across plain and FSDP2-sharded DTensor parameters."""
    if not parameters:
        return 0.0
    try:
        from torch.distributed.tensor import DTensor, Shard
    except Exception:
        return _l2_grad_norm(parameters)

    sharded_sq = 0.0
    replicated_sq = 0.0
    has_sharded = False
    for p in parameters:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if isinstance(g, DTensor):
            local_sq = float(g.to_local().float().pow(2).sum().item())
            if any(isinstance(pl, Shard) for pl in g.placements):
                sharded_sq += local_sq
                has_sharded = True
            else:
                replicated_sq += local_sq
        else:
            replicated_sq += float(g.float().pow(2).sum().item())
    if has_sharded and dist.is_initialized():
        sq_tensor = torch.tensor(sharded_sq, device=device, dtype=torch.float64)
        dist.all_reduce(sq_tensor, op=dist.ReduceOp.SUM)
        sharded_sq = float(sq_tensor.item())
    return math.sqrt(sharded_sq + replicated_sq)


def _scale_grads_(parameters: Sequence[nn.Parameter], scale: float) -> None:
    if scale >= 1.0:
        return
    for p in parameters:
        if p.grad is None:
            continue
        if _is_dtensor(p.grad):
            p.grad.to_local().mul_(scale)
        else:
            p.grad.mul_(scale)


def _wrap_action_model_fsdp2(action_model: ActionPatchModel) -> ActionPatchModel:
    """Apply PyTorch FSDP2 block-wise sharding with BF16 compute/reduce and FP32 master weights."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mp_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.bfloat16,
        output_dtype=torch.bfloat16,
        cast_forward_inputs=False,
    )
    transformer = action_model.transformer
    for block in getattr(transformer, "transformer_blocks", ()):
        fully_shard(block, mp_policy=mp_policy)
    for block in getattr(transformer, "single_transformer_blocks", ()):
        fully_shard(block, mp_policy=mp_policy)
    fully_shard(transformer, mp_policy=mp_policy, reshard_after_forward=False)
    fully_shard(action_model, mp_policy=mp_policy, reshard_after_forward=False)
    return action_model


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train the Runwu-AtomWAM World-Action Model."
    )
    p.add_argument("--index", type=Path, required=True, help="Path to wam_index.pt generated by data_processing")
    p.add_argument("--dataset-stats", type=Path, default=None, help="Path to dataset_stats.json (default: sibling of --index)")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for exported WAM inference bundle")
    p.add_argument("--qwen-path", type=str, required=True, help="Local path or repo ID for Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--vae-path", type=str, required=True, help="Local path or repo ID for FLUX.2-klein-base-4B VAE")
    p.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional warm-start WAM bundle (released wam/ directory)",
    )
    p.add_argument(
        "--dit-path",
        type=str,
        default=None,
        help="Optional Flux2Transformer2DModel pretrained path when training without --init-checkpoint",
    )
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--local-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--vlm-lora-lr-scale", type=float, default=1.0)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--video-loss-weight", type=float, default=1.0)
    p.add_argument("--action-loss-weight", type=float, default=1.0)
    p.add_argument("--gripper-loss-multiplier", type=float, default=2.0)
    p.add_argument("--prefix-steps", type=int, default=8, help="Executed action prefix length for upweighting")
    p.add_argument("--prefix-weight", type=float, default=2.0, help="Weight multiplier for the executed action prefix")
    p.add_argument("--lora-rank", type=int, default=64)
    p.add_argument("--lora-alpha", type=float, default=128.0)
    p.add_argument(
        "--freeze-vlm-lora",
        dest="freeze_vlm_lora",
        action="store_true",
        default=True,
        help="Freeze Qwen3-VL LoRA parameters during DiT fine-tuning (default: True)",
    )
    p.add_argument(
        "--no-freeze-vlm-lora",
        "--train-vlm-lora",
        dest="freeze_vlm_lora",
        action="store_false",
        help="Unfreeze and jointly fine-tune Qwen3-VL LoRA adapters",
    )
    p.add_argument("--freeze-proprio", action="store_true", default=True)
    p.add_argument("--no-freeze-proprio", dest="freeze_proprio", action="store_false")
    p.add_argument("--dit-gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--no-dit-gradient-checkpointing", dest="dit_gradient_checkpointing", action="store_false")
    p.add_argument("--vlm-gradient-checkpointing", action="store_true", default=True)
    p.add_argument("--no-vlm-gradient-checkpointing", dest="vlm_gradient_checkpointing", action="store_false")
    p.add_argument(
        "--cpu-offload-dit-optimizer",
        action="store_true",
        default=True,
        help="Single-GPU CUDA mode: keep DiT compute weights in BF16 on GPU with FP32 master/AdamW on CPU",
    )
    p.add_argument("--no-cpu-offload-dit-optimizer", dest="cpu_offload_dit_optimizer", action="store_false")
    p.add_argument("--ms-no-history-prob", type=float, default=0.02)
    p.add_argument("--ms-slot-dropout-prob", type=float, default=0.10)
    p.add_argument("--slot0-dropout-prob", type=float, default=0.0)
    p.add_argument("--slot0-max-jitter-frames", type=int, default=0)
    p.add_argument("--vlm-history-jitter", type=int, default=1)
    p.add_argument("--enable-visual-aug", action="store_true", default=False)
    p.add_argument("--visual-aug-tables-dir", type=Path, default=None)
    p.add_argument("--visual-aug-prob", type=float, default=0.48)
    p.add_argument("--photo-aug-prob", type=float, default=0.55)
    p.add_argument("--visual-aug-exclude-tasks", type=str, default="")
    p.add_argument("--bsmntw", action="store_true", default=True)
    p.add_argument("--no-bsmntw", dest="bsmntw", action="store_false")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    return p


def main(argv: list[str] | None = None) -> None:
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    args = build_arg_parser().parse_args(argv)
    train_vlm_lora = not bool(args.freeze_vlm_lora)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        model_dtype = torch.bfloat16
        torch.cuda.reset_peak_memory_stats(device)
    else:
        device = torch.device("cpu")
        model_dtype = torch.float32

    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        pg_kwargs: dict[str, Any] = {"timeout": timedelta(minutes=30)}
        if use_cuda:
            pg_kwargs["device_id"] = device
        dist.init_process_group(backend, **pg_kwargs)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    if use_cuda:
        torch.cuda.manual_seed(args.seed + rank)

    stats_path = args.dataset_stats or (args.index.parent / "dataset_stats.json")
    if args.init_checkpoint is not None and (args.init_checkpoint / "dataset_stats.json").is_file() and args.dataset_stats is None:
        stats_path = args.init_checkpoint / "dataset_stats.json"
    if not stats_path.is_file():
        raise FileNotFoundError(f"dataset_stats.json not found: {stats_path}")

    base_meta: dict[str, Any] = {}
    init_lora: dict[str, torch.Tensor] | None = None
    if args.init_checkpoint is not None:
        init_dir = args.init_checkpoint.expanduser().resolve()
        base_meta = read_checkpoint_config(init_dir, verify_checksums=(rank == 0), require_t0_fullres=False)
        payload = torch.load(init_dir / "model.pt", map_location="cpu", weights_only=True)
        with torch.device("meta"):
            transformer = Flux2Transformer2DModel.from_config(payload["dit_config"])
            action_model = ActionPatchModel(
                transformer,
                action_dim=int(base_meta.get("action_dim", 80)),
                state_dim=int(base_meta.get("state_dim", 80)),
                action_scale=float(base_meta.get("action_scale", 1.0)),
            )
        action_model.load_state_dict(payload["dit"], strict=True, assign=True)
        dit_config = dict(payload["dit_config"])
        init_lora = {k: v.detach().clone() for k, v in payload["qwen_lora"].items()}
        del payload
        lora_cfg = base_meta.get("vl_lora") or {}
        lora_rank = int(lora_cfg.get("rank", args.lora_rank))
        lora_alpha = float(lora_cfg.get("alpha", args.lora_alpha))
    elif args.dit_path:
        dit_local = Path(args.dit_path).expanduser().is_dir()
        transformer = Flux2Transformer2DModel.from_pretrained(
            args.dit_path, torch_dtype=torch.float32, local_files_only=dit_local
        )
        action_model = ActionPatchModel(transformer, action_dim=80, state_dim=80, action_scale=1.0)
        dit_config = dict(transformer.config)
        lora_rank = int(args.lora_rank)
        lora_alpha = float(args.lora_alpha)
    else:
        raise ValueError("Provide either --init-checkpoint or --dit-path to initialize the Action DiT")

    if args.freeze_proprio:
        action_model.proprio_encoder.requires_grad_(False)
    frozen_dit_keys = tuple(n for n, p in action_model.named_parameters() if not p.requires_grad)

    if args.dit_gradient_checkpointing and hasattr(action_model.transformer, "enable_gradient_checkpointing"):
        action_model.transformer.enable_gradient_checkpointing(
            gradient_checkpointing_func=functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        )

    use_fsdp2 = use_cuda and world_size > 1
    use_cpu_offload = use_cuda and world_size == 1 and bool(args.cpu_offload_dit_optimizer)

    cpu_dit_opt: _CPUOffloadFP32AdamW | None = None
    frozen_dit_cpu: dict[str, torch.Tensor] | None = None
    dit_optimizer: torch.optim.Optimizer | None = None

    if use_cpu_offload:
        dit_ema: FP32EMA | None = FP32EMA(
            action_model.state_dict(), decay=args.ema_decay, frozen_keys=frozen_dit_keys
        )
        frozen_dit_cpu = {
            k: v.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, v in action_model.state_dict().items()
            if k in frozen_dit_keys
        }
        named_dit_trainable = [(n, p) for n, p in action_model.named_parameters() if p.requires_grad]
        cpu_dit_opt = _CPUOffloadFP32AdamW(
            named_dit_trainable,
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        action_model.to(device=device, dtype=torch.bfloat16)
        dit_params = [p for _, p in named_dit_trainable]
        train_model: nn.Module = action_model
    elif use_fsdp2:
        action_model.to(device=device)
        action_model = _wrap_action_model_fsdp2(action_model)
        torch.cuda.empty_cache()
        dit_params = [p for p in action_model.parameters() if p.requires_grad]
        dit_optimizer = torch.optim.AdamW(
            [{"params": dit_params, "lr": args.lr, "weight_decay": args.weight_decay}]
        )
        dit_ema = FP32EMA(action_model.state_dict(), decay=args.ema_decay, frozen_keys=frozen_dit_keys)
        train_model = action_model
    else:
        action_model.to(device=device)
        dit_params = [p for p in action_model.parameters() if p.requires_grad]
        dit_optimizer = torch.optim.AdamW(
            [{"params": dit_params, "lr": args.lr, "weight_decay": args.weight_decay}]
        )
        dit_ema = (
            FP32EMA(action_model.state_dict(), decay=args.ema_decay, frozen_keys=frozen_dit_keys)
            if rank == 0
            else None
        )
        train_model = (
            DistributedDataParallel(action_model, device_ids=[local_rank] if use_cuda else None)
            if world_size > 1
            else action_model
        )

    video_size = tuple(int(v) for v in base_meta.get("video_size", (320, 288)))
    vl_image_size = tuple(int(v) for v in base_meta.get("vl_image_size", (448, 448)))

    vl_encoder = VLPromptEncoder(
        args.qwen_path,
        qwen_layers=base_meta.get("condition_layers", (9, 18, 27)),
        summary_layers=base_meta.get("summary_layers", (18, 27, 36)),
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        device=str(device),
        torch_dtype=model_dtype,
    )
    if init_lora is not None:
        vl_encoder.load_lora_weights(init_lora)
        del init_lora

    if train_vlm_lora:
        vl_lora_params = vl_encoder.enable_lora_training(init_if_zero=(args.init_checkpoint is None))
        if world_size > 1:
            with torch.no_grad():
                for p in vl_lora_params:
                    dist.broadcast(p, src=0)
        if args.vlm_gradient_checkpointing:
            if hasattr(vl_encoder.vl_model, "gradient_checkpointing_enable"):
                vl_encoder.vl_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            elif hasattr(vl_encoder.vl.language_model, "gradient_checkpointing_enable"):
                vl_encoder.vl.language_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
        vl_encoder.vl.language_model.train()
        if hasattr(vl_encoder.vl, "visual"):
            vl_encoder.vl.visual.eval()
    else:
        vl_lora_params = []
        vl_encoder.eval().requires_grad_(False)

    lora_optimizer: torch.optim.Optimizer | None = None
    if vl_lora_params:
        lora_optimizer = torch.optim.AdamW(
            [
                {
                    "params": vl_lora_params,
                    "lr": args.lr * float(args.vlm_lora_lr_scale),
                    "weight_decay": args.weight_decay,
                }
            ]
        )

    vae_local = Path(args.vae_path).expanduser().is_dir()
    vae_raw = AutoencoderKLFlux2.from_pretrained(args.vae_path, torch_dtype=model_dtype, local_files_only=vae_local)
    vae = VideoVAE(vae_raw).to(device=device, dtype=model_dtype).eval().requires_grad_(False)

    codec = VLMPromptCodec(
        vl_encoder.processor,
        vl_image_size,
        history_image_size=vl_image_size,
        history_pool=(4, 4),
        history_period_s=1.0,
        max_history=NUM_HISTORY_SLOTS,
        multi_scale_history=True,
    )
    visual_augmenter = None
    if args.enable_visual_aug:
        exclude_set = {t.strip() for t in args.visual_aug_exclude_tasks.split(",") if t.strip()}
        visual_augmenter = TriCameraVisualAugmenter(
            tables_dir=args.visual_aug_tables_dir,
            exclude_tasks=exclude_set,
        )

    dataset = WAMDataset(
        args.index,
        stats_path,
        codec,
        video_size=video_size,
        vl_image_size=vl_image_size,
        action_horizon=int(base_meta.get("action_horizon", 16)),
        ms_no_history_prob=args.ms_no_history_prob,
        ms_slot_dropout_prob=args.ms_slot_dropout_prob,
        slot0_dropout_prob=args.slot0_dropout_prob,
        slot0_max_jitter_frames=args.slot0_max_jitter_frames,
        vlm_history_jitter=args.vlm_history_jitter,
        visual_augmenter=visual_augmenter,
        visual_aug_prob=args.visual_aug_prob if args.enable_visual_aug else 0.0,
        photo_aug_prob=args.photo_aug_prob if args.enable_visual_aug else 0.0,
    )

    micro_per_step = int(args.local_batch) * int(args.grad_accum)
    sampler = DistributedStepSampler(
        len(dataset),
        rank=rank,
        world_size=world_size,
        total_steps=args.steps,
        micro_per_step=micro_per_step,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.local_batch,
        sampler=sampler,
        collate_fn=collate_wam_batch,
        num_workers=args.num_workers,
        pin_memory=use_cuda,
    )

    warmup = max(1, min(int(args.warmup_steps), max(1, args.steps)))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = min(1.0, float(step_idx - warmup) / float(max(1, args.steps - warmup)))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    dit_base_opt = cpu_dit_opt.optimizer if cpu_dit_opt is not None else dit_optimizer
    assert dit_base_opt is not None
    dit_lr_scheduler = torch.optim.lr_scheduler.LambdaLR(dit_base_opt, _lr_lambda)
    lora_lr_scheduler = (
        torch.optim.lr_scheduler.LambdaLR(lora_optimizer, _lr_lambda)
        if lora_optimizer is not None
        else None
    )
    flow_scheduler = FlowMatchScheduler(num_train_timesteps=1000, shift=5.0)
    lora_ema = FP32EMA(vl_encoder.lora_state_dict(), decay=args.ema_decay) if rank == 0 else None

    if rank == 0:
        mode_tag = "fsdp2" if use_fsdp2 else ("single_gpu_cpu_offload" if use_cpu_offload else ("ddp" if world_size > 1 else "local"))
        logger.info(
            "[WAM] Ready schedule=%s mode=%s world_size=%d local_batch=%d grad_accum=%d dit_gc=%s vlm_gc=%s freeze_vlm_lora=%s",
            HISTORY_SCHEDULE_T0_FULLRES,
            mode_tag,
            world_size,
            args.local_batch,
            args.grad_accum,
            args.dit_gradient_checkpointing,
            args.vlm_gradient_checkpointing and train_vlm_lora,
            args.freeze_vlm_lora,
        )

    data_iter = iter(loader)

    def _export_checkpoint(target_dir: Path, step_num: int) -> None:
        dit_full = dit_ema.full_state_dict(device=device, rank=rank) if dit_ema is not None else None
        if rank == 0:
            assert dit_full is not None and lora_ema is not None
            exported = export_wam_bundle(
                output_dir=target_dir,
                dit_ema_state=dit_full,
                dit_config=dit_config,
                qwen_lora_ema_state=lora_ema.state_dict(),
                stats_path=stats_path,
                base_meta=base_meta,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                video_size=video_size,
                vl_image_size=vl_image_size,
                step=step_num,
            )
            logger.info("[WAM] Exported inference-ready checkpoint bundle to %s", exported)
        del dit_full
        if dist.is_initialized():
            dist.barrier()

    try:
        for step in range(1, args.steps + 1):
            t0 = time.perf_counter()
            if cpu_dit_opt is not None:
                cpu_dit_opt.zero_grad()
            elif dit_optimizer is not None:
                dit_optimizer.zero_grad(set_to_none=True)
            if lora_optimizer is not None:
                lora_optimizer.zero_grad(set_to_none=True)

            loss_sum = 0.0
            act_sum = 0.0
            dyn_sum = 0.0

            for ga in range(args.grad_accum):
                batch = next(data_iter)
                sync_ctx = (
                    train_model.no_sync()
                    if (isinstance(train_model, DistributedDataParallel) and ga < args.grad_accum - 1)
                    else contextlib.nullcontext()
                )
                amp_ctx = (
                    torch.amp.autocast("cuda", dtype=torch.bfloat16)
                    if (use_cuda and not use_fsdp2)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    encoded = encode_wam_batch_t0_fullres(
                        batch=batch,
                        action_model=action_model,
                        vl_encoder=vl_encoder,
                        vae=vae,
                        device=device,
                        model_dtype=model_dtype,
                        train_vlm_lora=train_vlm_lora,
                    )
                    with amp_ctx:
                        losses = compute_flow_matching_loss(
                            model=train_model,
                            scheduler=flow_scheduler,
                            encoded=encoded,
                            action_dim_is_pad=batch["action_dim_is_pad"],
                            action_is_pad=batch["action_is_pad"],
                            video_loss_weight=args.video_loss_weight,
                            action_loss_weight=args.action_loss_weight,
                            gripper_loss_multiplier=args.gripper_loss_multiplier,
                            prefix_steps=args.prefix_steps,
                            prefix_weight=args.prefix_weight,
                            bsmntw_enabled=args.bsmntw,
                        )
                        scaled = losses["total_loss"] / float(args.grad_accum)
                    scaled.backward()
                loss_sum += float(losses["total_loss"].detach().item()) / float(args.grad_accum)
                act_sum += float(losses["action_loss"].detach().item()) / float(args.grad_accum)
                dyn_sum += float(losses["dynamics_loss"].detach().item()) / float(args.grad_accum)

            if world_size > 1 and vl_lora_params:
                for p in vl_lora_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(float(world_size))

            dit_grad_norm = _distributed_l2_grad_norm(dit_params, device)
            vl_lora_grad_norm = _distributed_l2_grad_norm(vl_lora_params, device)
            grad_norm = math.hypot(dit_grad_norm, vl_lora_grad_norm)
            if not (math.isfinite(dit_grad_norm) and math.isfinite(vl_lora_grad_norm) and math.isfinite(grad_norm)):
                raise FloatingPointError(
                    f"Non-finite grad norm at step {step}: dit={dit_grad_norm} lora={vl_lora_grad_norm}"
                )

            clip_scale = (
                min(1.0, float(args.max_grad_norm) / (grad_norm + 1e-6))
                if args.max_grad_norm > 0.0
                else 1.0
            )
            if lora_optimizer is not None:
                _scale_grads_(vl_lora_params, clip_scale)
                lora_optimizer.step()
            if cpu_dit_opt is not None:
                cpu_dit_opt.step(grad_scale=clip_scale)
            elif dit_optimizer is not None:
                _scale_grads_(dit_params, clip_scale)
                dit_optimizer.step()

            dit_lr_scheduler.step()
            if lora_lr_scheduler is not None:
                lora_lr_scheduler.step()

            if dit_ema is not None:
                if cpu_dit_opt is not None:
                    assert frozen_dit_cpu is not None
                    dit_ema.update(cpu_dit_opt.master_state_dict(frozen_dit_cpu))
                elif use_fsdp2 or rank == 0:
                    dit_ema.update(action_model.state_dict())

            if rank == 0:
                assert lora_ema is not None
                if train_vlm_lora:
                    lora_ema.update(vl_encoder.lora_state_dict())

                if step == 1 or step % args.log_every == 0 or step == args.steps:
                    dt = time.perf_counter() - t0
                    peak_gb = (
                        torch.cuda.max_memory_allocated(device) / float(1024**3)
                        if use_cuda
                        else 0.0
                    )
                    logger.info(
                        "[WAM step %d/%d] total=%.5f act=%.5f dyn=%.5f lr=%.2e gn=%.4f dit_gn=%.4f lora_gn=%.4f peak_mem=%.2fGB sec=%.2f",
                        step,
                        args.steps,
                        loss_sum,
                        act_sum,
                        dyn_sum,
                        dit_base_opt.param_groups[0]["lr"],
                        grad_norm,
                        dit_grad_norm,
                        vl_lora_grad_norm,
                        peak_gb,
                        dt,
                    )

            if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                step_dir = args.output_dir.parent / f"{args.output_dir.name}_step_{step:06d}"
                _export_checkpoint(step_dir, step)

        _export_checkpoint(args.output_dir, args.steps)
    finally:
        dataset.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
