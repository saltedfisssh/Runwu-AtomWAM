"""Temporal history indexing, multi-scale samplers, and episode buffers for Runwu-AtomWAM."""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image
import torch

RAW_FPS = 25.0

NUM_HISTORY_SLOTS = 20
HISTORY_SCHEDULE_T0_FULLRES = "ms20_52s_t0_fullres"
HISTORY_SCHEDULE_MS20 = "ms20_52s_t0"
SLOT0_ROPE_TIME = -20.0
SLOT0_MIN_T_FRAMES = 25
SLOT0_DEFAULT_MAX_JITTER_FRAMES = 0
VLM_ANCHOR_MIN_GAP_FRAMES = 15

# 19 relative bins (oldest -> newest, seconds) for Slots 1..19:
# 11 far-field log bins (52s..10s) + 8 near-field 1 Hz bins (8s..1s).
MS_REL_BINS_SEC: tuple[tuple[float, float], ...] = (
    (50.0, 54.0),
    (44.0, 48.0),
    (38.0, 42.0),
    (33.5, 36.5),
    (28.5, 31.5),
    (24.5, 27.5),
    (20.5, 23.5),
    (17.0, 19.0),
    (14.0, 16.0),
    (11.2, 12.8),
    (9.4, 10.6),
    (7.6, 8.4),
    (6.6, 7.4),
    (5.6, 6.4),
    (4.6, 5.4),
    (3.6, 4.4),
    (2.6, 3.4),
    (1.6, 2.4),
    (0.6, 1.4),
)

# 19 relative VLM history offsets (oldest -> newest, seconds) paired with pinned t=0 anchor -> <= 20 frames.
VLM_REL_OFFSETS_SEC: tuple[float, ...] = (
    52.0, 46.0, 40.0, 35.0, 30.0, 26.0, 22.0, 18.0, 15.0, 12.0, 10.0,
    8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0,
)


def ms_bins_sec_to_frames(
    bins_sec: Sequence[Sequence[float]] = MS_REL_BINS_SEC,
    *,
    fps: float = RAW_FPS,
) -> list[tuple[int, int, int]]:
    """Return `[(lo_f, hi_f, centre_f), ...]` sorted strictly oldest -> newest."""
    out: list[tuple[int, int, int]] = []
    for lo, hi in bins_sec:
        lo_f = max(1, int(round(float(lo) * float(fps))))
        hi_f = max(lo_f, int(round(float(hi) * float(fps))))
        centre_f = (lo_f + hi_f) // 2
        out.append((lo_f, hi_f, centre_f))
    out.sort(key=lambda b: b[0], reverse=True)
    for i in range(len(out) - 1):
        if not out[i][0] > out[i + 1][1]:
            raise ValueError(f"Overlapping multi-scale history bins: {out[i]} vs {out[i + 1]}")
    return out


def eval_dit_history_indices(current_t: int, *, fps: float = RAW_FPS) -> list[int | None]:
    """Deterministic inference DiT 20-slot history indices (oldest -> newest): Slot 0 pinned `t=0` + Slots 1..19."""
    t = int(current_t)
    bins = ms_bins_sec_to_frames(MS_REL_BINS_SEC, fps=fps)
    out: list[int | None] = [0 if t >= SLOT0_MIN_T_FRAMES else None]
    for lo_f, hi_f, centre_f in bins:
        hi_eff = min(hi_f, t)
        if hi_eff < lo_f:
            out.append(None)
        else:
            out.append(t - min(centre_f, hi_eff))
    if len(out) != NUM_HISTORY_SLOTS:
        raise RuntimeError(f"Expected {NUM_HISTORY_SLOTS} history slots, got {len(out)}")
    return out


def eval_vlm_history_indices(current_t: int, *, fps: float = RAW_FPS) -> list[int]:
    """Deterministic inference VLM history indices (oldest -> newest, 0 <= K <= 20)."""
    t = int(current_t)
    offsets = [int(round(sec * float(fps))) for sec in VLM_REL_OFFSETS_SEC]
    rel: list[int] = []
    for d in offsets:
        d_c = max(1, d)
        if d_c > t:
            continue
        rel.append(t - d_c)
    if t >= SLOT0_MIN_T_FRAMES and (not rel or rel[0] >= VLM_ANCHOR_MIN_GAP_FRAMES):
        out = [0] + rel
    else:
        out = rel
    if len(out) > NUM_HISTORY_SLOTS:
        raise RuntimeError(f"Expected <= {NUM_HISTORY_SLOTS} VLM history frames, got {len(out)}")
    return out


class MSDenseHistorySampler:
    """Task-agnostic multi-scale 20-slot DiT history sampler (`ms20_52s_t0_fullres`) for training & inference."""

    def __init__(
        self,
        *,
        fps: float = RAW_FPS,
        slot_dropout_prob: float = 0.10,
        slot0_dropout_prob: float = 0.0,
        no_history_prob: float = 0.02,
        slot0_max_jitter_frames: int = SLOT0_DEFAULT_MAX_JITTER_FRAMES,
        random_num_slots: bool = False,
        deterministic: bool = False,
    ) -> None:
        self.fps = float(fps)
        self.schedule_id = HISTORY_SCHEDULE_T0_FULLRES
        self.rel_bins_triples = ms_bins_sec_to_frames(MS_REL_BINS_SEC, fps=self.fps)
        self.bins_frames = [(lo, hi) for lo, hi, _ in self.rel_bins_triples]
        self.num_slots = NUM_HISTORY_SLOTS
        self.slot_dropout_prob = float(slot_dropout_prob)
        self.slot0_dropout_prob = float(slot0_dropout_prob)
        self.no_history_prob = float(no_history_prob)
        self.slot0_max_jitter_frames = max(0, int(slot0_max_jitter_frames))
        self.random_num_slots = bool(random_num_slots)
        self.deterministic = bool(deterministic)
        self.max_lookback = max(hi for _, hi, _ in self.rel_bins_triples)

    def sample_deterministic(self, current_t: int) -> list[int | None]:
        t = int(current_t)
        out: list[int | None] = [0 if t >= SLOT0_MIN_T_FRAMES else None]
        for lo_f, hi_f, centre_f in self.rel_bins_triples:
            hi_eff = min(hi_f, t)
            if hi_eff < lo_f:
                out.append(None)
            else:
                out.append(t - min(centre_f, hi_eff))
        return out

    def sample(
        self,
        current_t: int,
        *,
        rng: torch.Generator | None = None,
    ) -> list[int | None]:
        t = int(current_t)
        if self.deterministic:
            return self.sample_deterministic(t)

        n = self.num_slots
        keep_slot0_always = self.slot0_dropout_prob <= 0.0
        drop_all_rest = self.no_history_prob > 0.0 and float(torch.rand((), generator=rng).item()) < self.no_history_prob
        if drop_all_rest and not keep_slot0_always:
            return [None] * n

        keep_newest = int(torch.randint(0, n + 1, (1,), generator=rng).item()) if self.random_num_slots else None
        out: list[int | None] = []

        # Slot 0: universal task-agnostic episode-start anchor (`t >= 25`).
        if t < SLOT0_MIN_T_FRAMES:
            out.append(None)
        elif self.slot0_dropout_prob > 0.0 and float(torch.rand((), generator=rng).item()) < self.slot0_dropout_prob:
            out.append(None)
        else:
            hi_anchor = min(self.slot0_max_jitter_frames, t - SLOT0_MIN_T_FRAMES)
            anchor_t = int(torch.randint(0, hi_anchor + 1, (1,), generator=rng).item()) if hi_anchor > 0 else 0
            out.append(anchor_t)

        # Slots 1..19: 11 far-field log bins + 8 near-field 1 Hz bins.
        if drop_all_rest:
            out.extend([None] * (n - 1))
        else:
            for lo_f, hi_f, _ in self.rel_bins_triples:
                hi_eff = min(hi_f, t)
                if hi_eff < lo_f:
                    out.append(None)
                    continue
                if self.slot_dropout_prob > 0.0 and float(torch.rand((), generator=rng).item()) < self.slot_dropout_prob:
                    out.append(None)
                    continue
                d = int(torch.randint(lo_f, hi_eff + 1, (1,), generator=rng).item())
                out.append(t - d)

        if keep_newest is not None:
            valid = [i for i, v in enumerate(out) if v is not None]
            for i in valid[: max(0, len(valid) - keep_newest)]:
                if keep_slot0_always and i == 0:
                    continue
                out[i] = None
        return out


class MSVLMHistorySampler:
    """Multi-scale 20-slot VLM history sampler (19 relative offsets + pinned `t=0`, oldest -> newest)."""

    def __init__(
        self,
        *,
        fps: float = RAW_FPS,
        jitter_frames: int = 0,
        image_size: tuple[int, int] = (448, 448),
        pool: tuple[int, int] = (4, 4),
    ) -> None:
        self.schedule_id = HISTORY_SCHEDULE_T0_FULLRES
        self.num_slots = NUM_HISTORY_SLOTS
        self.fps = float(fps)
        self.jitter_frames = max(0, int(jitter_frames))
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.pool = (int(pool[0]), int(pool[1]))
        self.offsets = [int(round(sec * self.fps)) for sec in VLM_REL_OFFSETS_SEC]
        min_gap = min(a - b for a, b in zip(self.offsets[:-1], self.offsets[1:]))
        if self.jitter_frames * 2 >= min_gap:
            raise ValueError(f"jitter_frames={self.jitter_frames} could reorder offsets (min_gap={min_gap})")
        self.max_lookback = max(self.offsets)

    def sample(self, current_t: int, rng: torch.Generator | None = None) -> list[int]:
        t = int(current_t)
        rel: list[int] = []
        for d in self.offsets:
            if self.jitter_frames > 0:
                d = d + int(torch.randint(-self.jitter_frames, self.jitter_frames + 1, (1,), generator=rng).item())
            d = max(d, 1)
            if d > t:
                continue
            rel.append(t - d)

        if t >= SLOT0_MIN_T_FRAMES and (not rel or rel[0] >= VLM_ANCHOR_MIN_GAP_FRAMES):
            if self.jitter_frames > 0:
                max_a = min(self.jitter_frames, rel[0] - 1) if rel else self.jitter_frames
                a_t = int(torch.randint(0, max(0, max_a) + 1, (1,), generator=rng).item())
            else:
                a_t = 0
            return [a_t] + rel
        return rel


def ms_history20_t0_fullres_metadata(video_size: tuple[int, int] = (320, 288)) -> dict[str, Any]:
    """Structured metadata stamped into exported `awomo_config.json`."""
    h, w = int(video_size[0]), int(video_size[1])
    h_lat, w_lat = h // 16, w // 16
    slot0_tokens = h_lat * w_lat
    rest_tokens = (NUM_HISTORY_SLOTS - 1) * 16
    cur_tokens = h_lat * w_lat
    return {
        "history_schedule": HISTORY_SCHEDULE_T0_FULLRES,
        "num_slots": NUM_HISTORY_SLOTS,
        "slot0_anchor": "t0_pinned",
        "slot0_fullres": True,
        "slot0_grid": [h_lat, w_lat],
        "slot0_tokens": slot0_tokens,
        "slot0_rope_time": SLOT0_ROPE_TIME,
        "slot0_min_t_frames": SLOT0_MIN_T_FRAMES,
        "slot0_max_jitter_frames": SLOT0_DEFAULT_MAX_JITTER_FRAMES,
        "slots1_19_pool": [4, 4],
        "slots1_19_tokens": rest_tokens,
        "current_ref_tokens": cur_tokens,
        "total_clean_ref_tokens": slot0_tokens + rest_tokens + cur_tokens,
        "total_dit_tokens_with_target_and_action16": slot0_tokens + rest_tokens + cur_tokens + cur_tokens + 16,
        "rel_bins_sec_oldest_first": [[float(a), float(b)] for a, b in MS_REL_BINS_SEC],
        "vlm_rel_offsets_sec_oldest_first": [float(s) for s in VLM_REL_OFFSETS_SEC],
        "vlm_anchor_min_gap_frames": VLM_ANCHOR_MIN_GAP_FRAMES,
        "vlm_history_header": "Past {K} frames, oldest first:",
        "max_lookback_sec": 54.0,
        "max_lookback_frames": int(round(54.0 * RAW_FPS)),
    }


class Episode:
    """Per-environment 25 Hz rollout buffer with a permanently pinned `t=0` episode-start anchor."""

    def __init__(self, capacity: int, ep_idx: int = 0) -> None:
        self.vae_frames: deque[torch.Tensor] = deque(maxlen=capacity)
        self.vl_frames: deque[Image.Image] = deque(maxlen=capacity)
        self.init_vae_frame: torch.Tensor | None = None
        self.init_vl_frame: Image.Image | None = None
        self.state: np.ndarray | None = None
        self.step: int = -1
        self.calls: int = 0
        self.ep_idx: int = int(ep_idx)

    def frame_index(self, t: int) -> int:
        back = self.step - t
        if not 0 <= back < len(self.vae_frames):
            raise IndexError(f"Frame {t} is not buffered at step {self.step}")
        return len(self.vae_frames) - 1 - back

    def get_vae_frame(self, t: int) -> torch.Tensor:
        if t == 0 and self.init_vae_frame is not None:
            return self.init_vae_frame
        return self.vae_frames[self.frame_index(t)]

    def get_vl_frame(self, t: int) -> Image.Image:
        if t == 0 and self.init_vl_frame is not None:
            return self.init_vl_frame
        return self.vl_frames[self.frame_index(t)]
