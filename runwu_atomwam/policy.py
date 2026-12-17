"""End-to-end World-Action Model (WAM) inference policy for Runwu-AtomWAM."""
from __future__ import annotations

import atexit
from datetime import datetime, timezone
import gc
import json
import logging
from pathlib import Path
import signal
from typing import Any
import weakref

import numpy as np
from PIL import Image
import torch

from .codecs import (
    ACTIVE_ACTION_INDICES,
    GRIPPER_INDICES,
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
    Episode,
    MSDenseHistorySampler,
    MSVLMHistorySampler,
)
from .wam_backbone import (
    encode_wam_batch_t0_fullres,
    load_wam_checkpoint,
    resolve_history_schedule,
)

logger = logging.getLogger(__name__)


class RunwuAtomWAMPolicy:
    """End-to-end Runwu-AtomWAM World-Action Model inference policy."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        qwen_path: str | Path,
        vae_path: str | Path,
        device: str = "cuda",
        seed: int = 0,
        num_inference_steps: int = 10,
        shift: float = 5.0,
        noise_schedule: str = "official_per_step",
        input_color_order: str = "rgb",
        require_t0_fullres: bool = True,
        verify_checksums: bool = False,
        telemetry_jsonl: str | Path | None = None,
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for Runwu-AtomWAM policy but no CUDA device is available")
        self.base_seed = int(seed)
        self.noise_schedule = str(noise_schedule)
        if input_color_order not in ("rgb", "bgr"):
            raise ValueError(f"input_color_order must be 'rgb' or 'bgr', got {input_color_order!r}")
        self.input_color_order = input_color_order
        self.require_t0_fullres = bool(require_t0_fullres)
        self._ep_counter = 0

        self.model, self.vl_encoder, self.vae, self.meta = load_wam_checkpoint(
            self.checkpoint,
            qwen_path=qwen_path,
            vae_path=vae_path,
            device=self.device,
            verify_checksums=verify_checksums,
            require_t0_fullres=self.require_t0_fullres,
        )
        sched = resolve_history_schedule(self.meta)
        if sched != HISTORY_SCHEDULE_T0_FULLRES:
            raise ValueError(
                f"RunwuAtomWAMPolicy requires history_schedule={HISTORY_SCHEDULE_T0_FULLRES!r}, got {sched!r}"
            )
        self.history_schedule = sched

        self.steps = int(num_inference_steps or self.meta["scheduler"]["num_inference_steps"])
        self.shift = float(shift or self.meta["scheduler"]["shift"])
        self.horizon = int(self.meta.get("action_horizon", 16))
        self.active = list(self.meta.get("action_indices", ACTIVE_ACTION_INDICES))
        self.gripper = list(GRIPPER_INDICES)
        self.video_size = tuple(int(v) for v in self.meta.get("video_size", (320, 288)))
        self.vl_size = tuple(int(v) for v in self.meta.get("vl_image_size", (448, 448)))

        stats = load_dataset_stats_from_json(self.checkpoint / "dataset_stats.json")
        self.normalizer = LinearNormalizer(stats=stats, default_mode="z-score")

        self.ms_dit_sampler = MSDenseHistorySampler(fps=RAW_FPS, deterministic=True)
        self.vl_history = MSVLMHistorySampler(
            fps=RAW_FPS,
            jitter_frames=0,
            image_size=self.vl_size,
            pool=(4, 4),
        )
        self.codec = VLMPromptCodec(
            self.vl_encoder.processor,
            self.vl_size,
            history_image_size=self.vl_size,
            history_pool=(4, 4),
            history_period_s=1.0,
            max_history=NUM_HISTORY_SLOTS,
            multi_scale_history=True,
        )
        self.capacity = max(self.ms_dit_sampler.max_lookback, self.vl_history.max_lookback) + 1

        h, w = self.video_size
        slot0_tok = (h // 16) * (w // 16)
        rest_tok = (NUM_HISTORY_SLOTS - 1) * 16
        ref_tok = slot0_tok + rest_tok + slot0_tok
        dit_tok = ref_tok + slot0_tok + self.horizon
        msg_ms = (
            f"RUNWU_MS_HISTORY20_ACTIVE history_schedule={self.history_schedule} "
            f"capacity={self.capacity} t0_pinned=True vl_offsets={len(self.vl_history.offsets)}"
        )
        msg_t0 = (
            f"RUNWU_T0_FULLRES_ACTIVE history_schedule={self.history_schedule} "
            f"slot0_tokens={slot0_tok} slots1_19_tokens={rest_tok} "
            f"total_ref_tokens={ref_tok} dit_total_tokens={dit_tok}"
        )
        logger.info(msg_ms)
        logger.info(msg_t0)
        print(msg_ms, flush=True)
        print(msg_t0, flush=True)

        self._telemetry_jsonl: Path | None = Path(telemetry_jsonl) if telemetry_jsonl else None
        self._open_episodes: list[Episode] = []
        self._ep_task_text: dict[int, str] = {}
        self._ep_flushed: set[int] = set()
        self.last_step_info: dict[str, Any] = {}

        self_ref = weakref.ref(self)

        def _atexit_flush() -> None:
            obj = self_ref()
            if obj is not None:
                obj.flush_telemetry()

        atexit.register(_atexit_flush)
        self._install_sigterm_flush()

    def _install_sigterm_flush(self) -> None:
        prev = signal.getsignal(signal.SIGTERM)
        self_ref = weakref.ref(self)

        def _handler(signum: int, frame: Any) -> None:
            try:
                obj = self_ref()
                if obj is not None:
                    obj.flush_telemetry()
            except Exception:
                pass
            if callable(prev):
                prev(signum, frame)
            else:
                raise SystemExit(128 + signum)

        try:
            signal.signal(signal.SIGTERM, _handler)
        except ValueError:
            pass

    def _append_telemetry_row(self, row: dict[str, Any]) -> None:
        if self._telemetry_jsonl is None:
            return
        try:
            self._telemetry_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with self._telemetry_jsonl.open("a", encoding="utf-8") as tf:
                tf.write(json.dumps(row, ensure_ascii=False) + "\n")
                tf.flush()
        except OSError:
            pass

    def _episode_summary(self, ep: Episode) -> dict[str, Any]:
        return {
            "event": "episode_summary",
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ep_idx": ep.ep_idx,
            "history_schedule": self.history_schedule,
            "task": self._ep_task_text.get(ep.ep_idx, ""),
            "action_calls": int(ep.calls),
            "final_step": int(ep.step),
        }

    def flush_telemetry(self, *, release_flushed: bool = False) -> None:
        kept: list[Episode] = []
        for ep in self._open_episodes:
            if ep.ep_idx not in self._ep_flushed and ep.calls > 0:
                self._ep_flushed.add(ep.ep_idx)
                self._append_telemetry_row(self._episode_summary(ep))
            if release_flushed:
                ep.vae_frames.clear()
                ep.vl_frames.clear()
                ep.init_vae_frame = None
                ep.init_vl_frame = None
                continue
            kept.append(ep)
        if release_flushed:
            self._open_episodes = kept

    def new_episode(self) -> Episode:
        self.flush_telemetry(release_flushed=True)
        gc.collect()
        if torch.cuda.is_available() and self.device.type == "cuda":
            torch.cuda.empty_cache()
        ep = Episode(self.capacity, ep_idx=self._ep_counter)
        self._ep_counter += 1
        self._open_episodes.append(ep)
        return ep

    def push(self, episode: Episode, rgb_views: list[np.ndarray], state14: np.ndarray) -> None:
        views = [np.ascontiguousarray(np.asarray(v, dtype=np.uint8)) for v in rgb_views]
        mosaic = compose_robodojo_rgb_mosaic(views, color_order=self.input_color_order)
        vae_frame = resize_mosaic_for_vae(mosaic, self.video_size)
        vl_frame = Image.fromarray(mosaic).resize(self.vl_size, Image.Resampling.BILINEAR)
        episode.vae_frames.append(vae_frame)
        episode.vl_frames.append(vl_frame)

        state = np.asarray(state14, dtype=np.float32).reshape(-1)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError(f"Expected a finite 14-D joint state, got {state.shape}")
        episode.state = state
        episode.step += 1
        if episode.step == 0:
            episode.init_vae_frame = vae_frame.clone()
            episode.init_vl_frame = vl_frame.copy()

    def compute_step_seed(self, episode: Episode) -> int:
        if self.noise_schedule == "official_per_step":
            return int((self.base_seed * 1_000_000 + episode.ep_idx * 10_000 + episode.calls) & 0x7FFFFFFF)
        return int(self.base_seed)

    def build_batch(self, episode: Episode, instruction: str, *, allow_cache: bool = True) -> dict[str, Any]:
        if episode.step < 0 or episode.state is None:
            raise RuntimeError("No observation pushed for this episode")
        t = episode.step

        current_vae = episode.get_vae_frame(t)
        current_vl = episode.get_vl_frame(t)
        views = torch.stack([current_vae, current_vae]).unsqueeze(0) * 2.0 - 1.0
        video = views.permute(0, 2, 1, 3, 4).contiguous()

        h, w = self.video_size
        dit_indices = self.ms_dit_sampler.sample_deterministic(t)
        frames = torch.zeros(len(dit_indices), 3, h, w)
        valid = torch.zeros(len(dit_indices), dtype=torch.bool)
        for slot, ht in enumerate(dit_indices):
            if ht is None:
                continue
            frames[slot] = episode.get_vae_frame(ht)
            valid[slot] = True

        state = torch.from_numpy(episode.state).float()[None].repeat(self.horizon, 1)
        state = self.normalizer.normalizers["state"]["default"].forward(state).float()
        state = convert_normalized_gripper_semantics(
            state,
            gripper_indices=self.gripper,
            source_semantics="open_is_one",
            target_semantics="closed_is_one",
        )
        proprio = scatter_action_dims(state, output_dim=80, output_indices=self.active)

        vl_indices = self.vl_history.sample(t)
        vl_history = [episode.get_vl_frame(ht) for ht in vl_indices]
        inst_clean = clean_text(instruction)
        vlm = self.codec.encode_sample(inst_clean, current_vl, vl_history, allow_cache=allow_cache)
        return {
            "video": video[None],
            "history_frames": (frames * 2.0 - 1.0)[None],
            "history_valid_mask": valid[None],
            "action": torch.zeros(1, self.horizon, 80),
            "proprio": proprio[None],
            "vlm": collate_vlm([vlm]),
        }

    @torch.no_grad()
    def sample(self, batch: dict[str, Any], *, step_seed: int) -> torch.Tensor:
        enc = encode_wam_batch_t0_fullres(
            batch=batch,
            action_model=self.model,
            vl_encoder=self.vl_encoder,
            vae=self.vae,
            device=self.device,
            model_dtype=torch.bfloat16,
            train_vlm_lora=False,
        )
        sigma_min = 0.003 / 1.002
        sigmas = torch.linspace(1.0, sigma_min, self.steps)
        sigmas = self.shift * sigmas / (1.0 + (self.shift - 1.0) * sigmas)

        gen = torch.Generator(device=self.device).manual_seed(int(step_seed))
        noisy_image = torch.randn(enc["target"].shape, generator=gen, device=self.device, dtype=enc["target"].dtype)
        noisy_action = torch.randn(enc["action"].shape, generator=gen, device=self.device, dtype=enc["action"].dtype)
        unused = torch.ones(80, dtype=torch.bool, device=self.device)
        unused[self.active] = False
        initial = noisy_action.clone()

        for k in range(self.steps):
            timestep = (sigmas[k] * 1000).to(self.device, enc["target"].dtype).expand(noisy_action.shape[0])
            v_img, v_act = self.model(
                reference=enc["reference"],
                noisy_image=noisy_image,
                noisy_action=noisy_action,
                context=enc["context"],
                text_mask=enc["text_mask"],
                state=enc["state"],
                timestep=timestep,
                reference_ids=enc["reference_ids"],
                target_ids=enc["target_ids"],
                condition_mask=enc["condition_mask"],
            )
            v_act = torch.where(unused, initial.to(v_act.dtype), v_act)
            delta = (0.0 if k == self.steps - 1 else float(sigmas[k + 1])) - float(sigmas[k])
            noisy_image = noisy_image + v_img * delta
            noisy_action = noisy_action + v_act * delta
        return noisy_action[0].float().cpu()

    def to_joints(self, normalized80: torch.Tensor) -> np.ndarray:
        action = normalized80[:, self.active].float()
        action = convert_normalized_gripper_semantics(
            action,
            gripper_indices=self.gripper,
            source_semantics="closed_is_one",
            target_semantics="open_is_one",
        )
        out = self.normalizer.normalizers["action"]["default"].backward(action)
        return np.asarray(out, dtype=np.float32)

    def act(self, episode: Episode, instruction: str) -> np.ndarray:
        call_idx = int(episode.calls)
        step_seed = self.compute_step_seed(episode)
        prompt = clean_text(instruction)

        if episode.ep_idx not in self._ep_task_text and prompt:
            self._ep_task_text[episode.ep_idx] = prompt

        self.last_step_info = {
            "event": "action_call",
            "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "ep_idx": episode.ep_idx,
            "call_idx": call_idx,
            "step": int(episode.step),
            "step_seed": step_seed,
            "history_schedule": self.history_schedule,
            "prompt": prompt,
        }
        self._append_telemetry_row(self.last_step_info)

        episode.calls += 1
        batch = self.build_batch(episode, prompt, allow_cache=True)
        out = self.to_joints(self.sample(batch, step_seed=step_seed))
        if torch.cuda.is_available() and self.device.type == "cuda":
            total_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
            if total_gb <= 40.0:
                torch.cuda.empty_cache()
        return out
