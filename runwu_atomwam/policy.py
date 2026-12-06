"""Runwu-AtomWAM dual-system inference policy (Event-Memory Planner + World-Action Model)."""
from __future__ import annotations

import atexit
from collections import deque
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
import signal
import time
from typing import Any, Callable
import weakref

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .planner_protocol import EventMemoryController, EventMemoryState, PlannerClient, clean_text
from .wam_backbone import (
    ACTIVE_ACTION_INDICES,
    GRIPPER_INDICES,
    HISTORY_OFFSET_BINS_SEC,
    LinearNormalizer,
    VLMHistorySampler,
    VLMPromptCodec,
    collate_vlm,
    compose_robodojo_rgb_mosaic,
    convert_normalized_gripper_semantics,
    history_centres,
    load_dataset_stats_from_json,
    load_wam_checkpoint,
    resize_mosaic_for_vae,
    scatter_action_dims,
)

logger = logging.getLogger(__name__)


class Episode:
    """Per-environment rollout buffer storing 25 Hz history and first-frame anchor."""

    def __init__(self, capacity: int, ep_idx: int = 0) -> None:
        self.vae_frames: deque[torch.Tensor] = deque(maxlen=capacity)
        self.vl_frames: deque[Image.Image] = deque(maxlen=capacity)
        self.init_head_rgb: np.ndarray | None = None
        self.head_rgb_frames: deque[np.ndarray] = deque(maxlen=capacity)
        self.state: np.ndarray | None = None
        self.step: int = -1
        self.calls: int = 0
        self.ep_idx: int = int(ep_idx)
        self.event_state = EventMemoryState()

    def frame_index(self, t: int) -> int:
        back = self.step - t
        if not 0 <= back < len(self.vae_frames):
            raise IndexError(f"frame {t} is not buffered at step {self.step}")
        return len(self.vae_frames) - 1 - back

    def get_anchored_head_frames(self) -> tuple[list[np.ndarray], list[str]]:
        """Build [init_0s, -3s, -1s, 0s] RGB anchor window for the Event-Memory planner."""
        if not self.head_rgb_frames:
            return [], []
        cur = self.head_rgb_frames[-1]
        if self.step <= 0 or self.init_head_rgb is None:
            return [cur], ["0s"]
        buf = list(self.head_rgb_frames)
        n = len(buf)
        frames = [self.init_head_rgb]
        labels = ["init_0s"]
        for off, lbl in ((75, "-3s"), (25, "-1s")):
            idx = n - 1 - off
            if idx >= 0 and (self.step - off) > 0:
                frames.append(buf[idx])
                labels.append(lbl)
        frames.append(cur)
        labels.append("0s")
        return frames, labels


class RunwuAtomWAMPolicy:
    """Dual-system Runwu-AtomWAM inference policy."""

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        qwen_path: str | Path,
        vae_path: str | Path,
        planner_url: str | None = None,
        planner_fn: Callable[..., Any] | None = None,
        planner_timeout_s: float = 60.0,
        refresh_every_calls: int = 3,
        switch_confirm_k: int = 2,
        device: str = "cuda",
        seed: int = 0,
        num_inference_steps: int = 10,
        shift: float = 5.0,
        noise_schedule: str = "official_per_step",
        input_color_order: str = "rgb",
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
        self._ep_counter = 0

        self.model, self.vl_encoder, self.vae, self.meta = load_wam_checkpoint(
            self.checkpoint,
            qwen_path=qwen_path,
            vae_path=vae_path,
            device=self.device,
            verify_checksums=verify_checksums,
        )
        self.steps = int(num_inference_steps or self.meta["scheduler"]["num_inference_steps"])
        self.shift = float(shift or self.meta["scheduler"]["shift"])
        self.horizon = int(self.meta.get("action_horizon", 16))
        self.active = list(self.meta.get("action_indices", ACTIVE_ACTION_INDICES))
        self.gripper = list(GRIPPER_INDICES)
        self.video_size = tuple(int(v) for v in self.meta.get("video_size", (320, 288)))
        self.vl_size = tuple(int(v) for v in self.meta.get("vl_image_size", (448, 448)))

        stats = load_dataset_stats_from_json(self.checkpoint / "dataset_stats.json")
        self.normalizer = LinearNormalizer(stats=stats, default_mode="z-score")

        self.history = history_centres(HISTORY_OFFSET_BINS_SEC, fps=25.0)
        self.vl_history = VLMHistorySampler(
            num_slots=int(self.meta.get("history_slots", 20)),
            period_s=1.0,
            fps=25.0,
            image_size=self.vl_size,
            pool=(4, 4),
        )
        self.codec = VLMPromptCodec(
            self.vl_encoder.processor,
            self.vl_size,
            history_image_size=self.vl_size,
            history_pool=(4, 4),
            history_period_s=1.0,
            max_history=self.vl_history.num_slots,
        )
        self.capacity = max(max(hi for _, hi, _ in self.history), self.vl_history.max_lookback) + 1

        if planner_fn is None:
            if not planner_url:
                raise ValueError("Runwu-AtomWAM requires a running Event-Memory planner server URL (planner_url).")
            planner_fn = PlannerClient(planner_url, timeout=planner_timeout_s).query
        self.controller = EventMemoryController(
            planner_fn=planner_fn,
            refresh_every_calls=refresh_every_calls,
            switch_confirm_k=switch_confirm_k,
        )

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
        es = ep.event_state
        lats = es.planner_latencies_ms
        return {
            "event": "episode_summary",
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ep_idx": ep.ep_idx,
            "task": self._ep_task_text.get(ep.ep_idx, ""),
            "action_calls": int(ep.calls),
            "final_step": int(ep.step),
            "planner_queries": int(es.planner_queries),
            "keep_count": int(es.keep_count),
            "update_count": int(es.update_count),
            "parse_fail_count": int(es.parse_fail_count),
            "rpc_error_count": int(es.rpc_error_count),
            "subtask_switches": int(es.subtask_switches),
            "planner_p50_latency_ms": round(float(np.percentile(lats, 50)), 2) if lats else None,
            "planner_p95_latency_ms": round(float(np.percentile(lats, 95)), 2) if lats else None,
            "final_memory_items": list(es.memory_items),
            "final_active_subtask": es.active_subtask,
        }

    def flush_telemetry(self, *, release_flushed: bool = False) -> None:
        kept: list[Episode] = []
        for ep in self._open_episodes:
            if ep.ep_idx not in self._ep_flushed and ep.calls > 0:
                self._ep_flushed.add(ep.ep_idx)
                self._append_telemetry_row(self._episode_summary(ep))
            if release_flushed:
                ep.head_rgb_frames.clear()
                ep.vae_frames.clear()
                ep.vl_frames.clear()
                ep.init_head_rgb = None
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
        episode.vae_frames.append(resize_mosaic_for_vae(mosaic, self.video_size))
        episode.vl_frames.append(Image.fromarray(mosaic).resize(self.vl_size, Image.BILINEAR))

        head_rgb = views[0]
        if episode.init_head_rgb is None:
            episode.init_head_rgb = head_rgb.copy()
        episode.head_rgb_frames.append(head_rgb)

        state = np.asarray(state14, dtype=np.float32).reshape(-1)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError(f"Expected a finite 14-D joint state, got {state.shape}")
        episode.state = state
        episode.step += 1

    def compute_step_seed(self, episode: Episode) -> int:
        if self.noise_schedule == "official_per_step":
            return int((self.base_seed * 1_000_000 + episode.ep_idx * 10_000 + episode.calls) & 0x7FFFFFFF)
        return int(self.base_seed)

    def build_batch(self, episode: Episode, instruction: str, *, allow_cache: bool = True) -> dict[str, Any]:
        if episode.step < 0 or episode.state is None:
            raise RuntimeError("No observation pushed for this episode")
        t = episode.step

        current_vae = episode.vae_frames[episode.frame_index(t)]
        current_vl = episode.vl_frames[episode.frame_index(t)]
        views = torch.stack([current_vae, current_vae]).unsqueeze(0) * 2.0 - 1.0
        video = views.permute(0, 2, 1, 3, 4).contiguous()

        h, w = self.video_size
        frames = torch.zeros(len(self.history), 3, h, w)
        valid = torch.zeros(len(self.history), dtype=torch.bool)
        for slot, (lo, hi, centre) in enumerate(self.history):
            hi_eff = min(hi, t)
            if hi_eff < lo:
                continue
            frames[slot] = episode.vae_frames[episode.frame_index(t - min(centre, hi_eff))]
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

        vl_history = [episode.vl_frames[episode.frame_index(ht)] for ht in self.vl_history.sample(t)]
        vlm = self.codec.encode_sample(instruction.strip(), current_vl, vl_history, allow_cache=allow_cache)
        return {
            "video": video[None],
            "history_frames": (frames * 2.0 - 1.0)[None],
            "history_valid_mask": valid[None],
            "action": torch.zeros(1, self.horizon, 80),
            "proprio": proprio[None],
            "vlm": collate_vlm([vlm]),
        }

    @torch.no_grad()
    def _encode_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        vlm = {k: v.to(self.device, non_blocking=True) for k, v in batch["vlm"].items()}
        context, text_mask = self.vl_encoder.forward_vlm(vlm)

        video = batch["video"].to(self.device, dtype=torch.bfloat16, non_blocking=True)
        b, views, _, _, height, width = video.shape
        ref = self.vae.encode(video[:, 0, :, :1])[:, :, 0].flatten(2).transpose(1, 2)
        target = self.vae.encode(video[:, 0, :, -1:])[:, :, 0].flatten(2).transpose(1, 2)
        ref_ids = self.model.image_ids(height // 16, width // 16, 10, self.device)
        target_ids = self.model.image_ids(height // 16, width // 16, 0, self.device)

        history = batch["history_frames"].to(self.device, dtype=torch.bfloat16, non_blocking=True)
        valid = batch["history_valid_mask"].to(self.device, non_blocking=True)
        pooled = history.new_zeros(b * 20, 16, 128)
        selected = history.reshape(b * 20, 3, height, width)[valid.reshape(-1)]
        encoded_hist = []
        for start in range(0, len(selected), 16):
            latent = self.vae.encode(selected[start : start + 16].unsqueeze(2))[:, :, 0]
            encoded_hist.append(
                F.adaptive_avg_pool2d(latent.float(), (4, 4)).to(latent.dtype).flatten(2).transpose(1, 2)
            )
        if encoded_hist:
            pooled[valid.reshape(-1)] = torch.cat(encoded_hist)
        history_ids = torch.cat([self.model.image_ids(4, 4, slot - 20, self.device) for slot in range(20)])

        reference = torch.cat([pooled.reshape(b, 320, 128), ref], dim=1)
        reference_ids = torch.cat([history_ids, ref_ids])
        condition_mask = torch.cat(
            [valid.repeat_interleave(16, dim=1), torch.ones(b, target.shape[1], device=self.device, dtype=torch.bool)],
            dim=1,
        )
        action = batch["action"].to(self.device, dtype=torch.bfloat16, non_blocking=True)
        state = batch["proprio"][:, 0].to(self.device, dtype=torch.bfloat16, non_blocking=True)
        return {
            "reference": reference,
            "target": target,
            "action": action,
            "context": context,
            "text_mask": text_mask,
            "state": state,
            "reference_ids": reference_ids,
            "target_ids": target_ids,
            "condition_mask": condition_mask,
        }

    @torch.no_grad()
    def sample(self, batch: dict[str, Any], *, step_seed: int) -> torch.Tensor:
        enc = self._encode_batch(batch)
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
        anchored_frames, anchored_labels = episode.get_anchored_head_frames()
        estate = episode.event_state

        resolved = self.controller.resolve(
            task_text=instruction,
            call_idx=call_idx,
            step=int(episode.step),
            anchored_frames=anchored_frames,
            anchored_labels=anchored_labels,
            state=estate,
        )

        if episode.ep_idx not in self._ep_task_text and instruction:
            self._ep_task_text[episode.ep_idx] = clean_text(instruction)
        planner_queried = bool(resolved.get("planner_queried", False))

        self.last_step_info = {
            "event": "planner_query" if planner_queried else "action_call",
            "utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "ep_idx": episode.ep_idx,
            "call_idx": call_idx,
            "step": int(episode.step),
            "step_seed": step_seed,
            "prompt": resolved["prompt"],
            "active_subtask": estate.active_subtask,
            "memory_items": list(estate.memory_items),
            "planner_queried": planner_queried,
            "last_decision": estate.last_decision,
            "last_status": estate.last_status,
            "last_memory_op": estate.last_memory_op,
            "planner_latency_ms": estate.last_planner_latency_ms if planner_queried else None,
            "logit_margin": estate.last_logit_margin if planner_queried else None,
            "target_uv": [round(float(x), 1) for x in resolved["target_uv"]],
            "m_target": bool(resolved["m_target"]),
            "place_uv": [round(float(x), 1) for x in resolved["place_uv"]],
            "m_place": bool(resolved["m_place"]),
            "parse_fail_count": int(estate.parse_fail_count),
            "rpc_error_count": int(estate.rpc_error_count),
        }
        self._append_telemetry_row(self.last_step_info)

        episode.calls += 1
        batch = self.build_batch(episode, resolved["prompt"], allow_cache=resolved["allow_cache"])
        out = self.to_joints(self.sample(batch, step_seed=step_seed))
        if torch.cuda.is_available() and self.device.type == "cuda":
            total_gb = torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
            if total_gb <= 40.0:
                torch.cuda.empty_cache()
        return out
