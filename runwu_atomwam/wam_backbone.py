"""Self-contained World-Action Model (WAM) inference backbone for Runwu-AtomWAM."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

RAW_FPS = 25.0
ACTIVE_ACTION_INDICES = (0, 1, 2, 3, 4, 5, 16, 29, 30, 31, 32, 33, 34, 45)
GRIPPER_INDICES = (6, 13)
HISTORY_OFFSET_BINS_SEC = tuple((k + 0.6, k + 1.4) for k in range(20))

QUESTION = "What should the robot do now? Answer with one short imperative sentence."
TEXT_LAYOUT = "prefix_v2"
_MAX_LONGEST_EDGE = 16777216
_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_GRIPPER_SEMANTICS = ("open_is_one", "closed_is_one")


# --------------------------------------------------------------------------- image mosaic & resizing


def compose_robodojo_rgb_mosaic(frames: Sequence[np.ndarray], *, color_order: str = "rgb") -> np.ndarray:
    """Compose [head, left_wrist, right_wrist] RGB uint8 arrays into the [1120, 960, 3] hero-top mosaic."""
    if color_order not in ("rgb", "bgr"):
        raise ValueError(f"Unsupported mosaic color_order={color_order!r}")
    if len(frames) != 3:
        raise ValueError("Hero-top mosaic requires exactly 3 views: head, left wrist, right wrist")

    output = np.zeros((1120, 960, 3), dtype=np.uint8)
    tiles = ((0, 0, 960, 736), (0, 736, 480, 384), (480, 736, 480, 384))
    for frame, (x, y, width, height) in zip(frames, tiles, strict=True):
        if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError("Each mosaic view must be a uint8 array of shape [H, W, 3]")
        if color_order == "bgr":
            frame = np.ascontiguousarray(frame[..., ::-1])
        src_h, src_w = frame.shape[:2]
        if min(src_h, src_w) <= 0:
            raise ValueError("Empty camera frame cannot be used for a mosaic")
        src_aspect = src_w / src_h
        tgt_aspect = width / height
        anisotropy = min(max(tgt_aspect / src_aspect, 1.0 / 1.05), 1.05)
        adj_aspect = src_aspect * anisotropy
        if adj_aspect >= tgt_aspect:
            resized_h = height
            resized_w = max(width, int(np.ceil(height * adj_aspect)))
        else:
            resized_w = width
            resized_h = max(height, int(np.ceil(width / adj_aspect)))
        crop_left = (resized_w - width) // 2
        crop_top = (resized_h - height) // 2
        resized = np.asarray(Image.fromarray(frame).resize((resized_w, resized_h), Image.Resampling.LANCZOS))
        output[y : y + height, x : x + width] = resized[crop_top : crop_top + height, crop_left : crop_left + width]
    return output


def resize_mosaic_for_vae(mosaic: np.ndarray, size_hw: tuple[int, int]) -> torch.Tensor:
    """Resize uint8 [1120, 960, 3] mosaic to float32 [3, H, W] in [0, 1]."""
    if mosaic.shape != (1120, 960, 3) or mosaic.dtype != np.uint8:
        raise ValueError("Expected uint8 [1120, 960, 3] mosaic before resizing")
    if len(size_hw) != 2 or min(size_hw) <= 0:
        raise ValueError("Mosaic output height/width must be positive")
    tensor = torch.from_numpy(mosaic.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return F.interpolate(tensor, size=size_hw, mode="bilinear", align_corners=False, antialias=True)[0]


# --------------------------------------------------------------------------- history & normalization


def history_centres(offset_bins_sec: Sequence[Sequence[float]], fps: float = RAW_FPS) -> list[tuple[int, int, int]]:
    bins = []
    for lo, hi in offset_bins_sec:
        lo_f = max(1, int(round(float(lo) * fps)))
        hi_f = max(lo_f, int(round(float(hi) * fps)))
        bins.append((lo_f, hi_f))
    bins.sort(key=lambda b: b[0], reverse=True)
    return [(lo, hi, (lo + hi) // 2) for lo, hi in bins]


def history_offsets_frames(num_slots: int, period_frames: float) -> list[int]:
    return [int(round(k * period_frames)) for k in range(int(num_slots), 0, -1)]


class VLMHistorySampler:
    """Fixed-period history sampler (oldest -> newest) for Qwen3-VL conditioning."""

    def __init__(
        self,
        num_slots: int = 20,
        period_s: float = 1.0,
        fps: float = RAW_FPS,
        image_size: tuple[int, int] = (448, 448),
        pool: tuple[int, int] = (4, 4),
        jitter_frames: int = 0,
    ) -> None:
        self.num_slots = int(num_slots)
        self.period_s = float(period_s)
        self.period_frames = float(period_s) * float(fps)
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.pool = (int(pool[0]), int(pool[1]))
        self.jitter_frames = max(0, int(jitter_frames))
        self.offsets = history_offsets_frames(self.num_slots, self.period_frames)
        self.max_lookback = max(self.offsets)

    def sample(self, current_t: int, rng: torch.Generator | None = None) -> list[int]:
        out: list[int] = []
        for d in self.offsets:
            if self.jitter_frames > 0:
                delta = int(torch.randint(-self.jitter_frames, self.jitter_frames + 1, (1,), generator=rng).item())
                d = d + delta
            d = max(d, 1)
            if d > current_t:
                continue
            out.append(current_t - d)
        return out


class SingleFieldLinearNormalizer:
    std_reg = 1e-8
    range_tol = 1e-4
    output_max = 1.0
    output_min = -1.0

    def __init__(self, stats: dict[str, torch.Tensor], mode: str = "z-score") -> None:
        self.stats = stats
        self.mode = mode
        if mode == "z-score":
            input_mean, input_std = stats["mean"], stats["std"]
            scale = 1.0 / (input_std + self.std_reg)
            offset = -input_mean / (input_std + self.std_reg)
        else:
            if mode == "min/max":
                input_min, input_max = stats["min"], stats["max"]
            elif mode == "q01/q99":
                input_min, input_max = stats["q01"], stats["q99"]
            else:
                lo, hi = map(float, mode.split("/"))
                input_min = torch.full_like(stats["min"], lo)
                input_max = torch.full_like(stats["max"], hi)
            input_range = input_max - input_min
            ignore_dim = input_range < self.range_tol
            input_range[ignore_dim] = self.output_max - self.output_min
            scale = (self.output_max - self.output_min) / input_range
            offset = self.output_min - scale * input_min
            offset[ignore_dim] = (self.output_max + self.output_min) / 2 - input_min[ignore_dim]
        self.scale = scale
        self.offset = offset

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x * self.scale + self.offset, -5.0, 5.0)

    def backward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.offset) / self.scale


class LinearNormalizer:
    def __init__(self, stats: dict[str, Any], default_mode: str = "z-score") -> None:
        self.normalizers: dict[str, dict[str, SingleFieldLinearNormalizer]] = {"action": {}, "state": {}}
        for field_name in ("action", "state"):
            cur_stats = {
                k.removeprefix("global_"): v
                for k, v in stats[field_name]["default"].items()
                if k.startswith("global_")
            }
            self.normalizers[field_name]["default"] = SingleFieldLinearNormalizer(cur_stats, mode=default_mode)


def load_dataset_stats_from_json(file_path: str | Path) -> dict[str, Any]:
    def _is_numeric_list(obj: Any) -> bool:
        if not isinstance(obj, list):
            return False
        if not obj:
            return True
        first = obj[0]
        if isinstance(first, (int, float)):
            return all(isinstance(x, (int, float)) for x in obj)
        if isinstance(first, list):
            return all(_is_numeric_list(item) for item in obj)
        return False

    def _convert(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            if _is_numeric_list(obj):
                return torch.from_numpy(np.array(obj)).to(torch.float32)
            return [_convert(item) for item in obj]
        return obj

    with Path(file_path).open("r", encoding="utf-8") as f:
        return _convert(json.load(f))


def convert_normalized_gripper_semantics(
    action: torch.Tensor,
    *,
    gripper_indices: Sequence[int],
    source_semantics: str,
    target_semantics: str,
) -> torch.Tensor:
    if source_semantics not in _GRIPPER_SEMANTICS or target_semantics not in _GRIPPER_SEMANTICS:
        raise ValueError(f"Unsupported gripper semantics: {source_semantics!r} -> {target_semantics!r}")
    if source_semantics == target_semantics or not gripper_indices:
        return action
    converted = action.clone()
    converted[..., list(gripper_indices)] = -converted[..., list(gripper_indices)]
    return converted


def scatter_action_dims(
    action: torch.Tensor,
    *,
    output_dim: int,
    output_indices: Sequence[int],
) -> torch.Tensor:
    indices = tuple(int(v) for v in output_indices)
    if len(indices) != action.shape[-1]:
        raise ValueError(f"mapping has {len(indices)} entries for action dim {action.shape[-1]}")
    output = action.new_zeros(*action.shape[:-1], int(output_dim))
    output[..., list(indices)] = action
    return output


# --------------------------------------------------------------------------- VLM prompt codec


class BoundedLRU(OrderedDict):
    def __init__(self, maxsize: int = 16384):
        super().__init__()
        self._maxsize = int(maxsize)

    def __getitem__(self, key):
        val = super().__getitem__(key)
        self.move_to_end(key)
        return val

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default

    def __setitem__(self, key, value):
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self._maxsize:
            self.popitem(last=False)


def build_vlm_messages(instruction: str, image: Image.Image, history: Sequence[Image.Image] = (), period_s: float = 1.0):
    history_list = list(history)
    content: list[dict[str, Any]] = []
    if history_list:
        content.append({"type": "text", "text": f"Past {len(history_list)} frames, {period_s:g} s apart, oldest first:"})
        content.extend({"type": "image", "image": h} for h in history_list)
        content.append({"type": "text", "text": "Current frame:"})
    content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": f"Instruction: {instruction}\n{QUESTION}"})
    return [{"role": "user", "content": content}]


class VLMPromptCodec:
    """Tokenizer/image-processor codec with bounded LRU cache and fast uncached splicing."""

    def __init__(
        self,
        processor: Any,
        image_size: tuple[int, int] = (448, 448),
        history_image_size: tuple[int, int] = (448, 448),
        history_pool: tuple[int, int] = (4, 4),
        history_period_s: float = 1.0,
        max_history: int = 20,
        cache_maxsize: int = 16384,
    ) -> None:
        self.proc = processor
        self.tok = processor.tokenizer
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.history_image_size = (int(history_image_size[0]), int(history_image_size[1]))
        self.history_pool = (int(history_pool[0]), int(history_pool[1]))
        self.history_period_s = float(history_period_s)
        self.max_history = int(max_history)

        ip = processor.image_processor
        self.patch_size = int(getattr(ip, "patch_size", 16))
        self.merge_size = int(getattr(ip, "merge_size", 2))
        factor = self.patch_size * self.merge_size
        ph, pw = self.history_pool
        self.history_llm_size = (pw * factor, ph * factor)
        self.history_llm_grid = torch.tensor([[1, ph * self.merge_size, pw * self.merge_size]], dtype=torch.long)
        self.history_images_kwargs = {
            "size": {
                "shortest_edge": self.history_llm_size[0] * self.history_llm_size[1],
                "longest_edge": _MAX_LONGEST_EDGE,
            }
        }
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.image_token_id = getattr(processor, "image_token_id", None) or self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.tokens_per_image = self._count_tokens(
            ip(images=[Image.new("RGB", self.image_size)], return_tensors="pt")["image_grid_thw"]
        )
        self.tokens_per_history_frame = self._count_tokens(self.history_llm_grid)
        vit_grid = ip(
            images=[Image.new("RGB", self.history_image_size)],
            return_tensors="pt",
            **self.history_images_kwargs,
        )["image_grid_thw"]
        self.history_vit_grid = vit_grid[0].tolist()
        self.vit_tokens_per_history_frame = self._count_tokens(vit_grid)
        if self.vit_tokens_per_history_frame < self.tokens_per_history_frame:
            raise ValueError(
                f"history_image_size={self.history_image_size} yields {self.vit_tokens_per_history_frame} "
                f"ViT tokens, fewer than {self.tokens_per_history_frame}"
            )
        self._cache: BoundedLRU = BoundedLRU(maxsize=cache_maxsize)
        self._hist_templates: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _count_tokens(self, grid: torch.Tensor) -> int:
        return int((grid[:, 0] * grid[:, 1] * grid[:, 2]).sum()) // (self.merge_size**2)

    def _find_span(self, ids: list[int], instruction: str) -> tuple[int, int] | None:
        s = instruction.strip()
        for variant in (" " + s, s, " " + s.rstrip("."), s.rstrip(".")):
            sub = self.tok(variant, add_special_tokens=False)["input_ids"]
            for drop_last in (0, 1):
                cand = sub[: len(sub) - drop_last]
                n = len(cand)
                if n < 3:
                    continue
                for i in range(len(ids) - n + 1):
                    if ids[i : i + n] == cand:
                        return i, i + n
        # Fallback for short 1-2 token instructions (e.g. offline debug smoke tests).
        for variant in (" " + s, s):
            cand = self.tok(variant, add_special_tokens=False)["input_ids"]
            if not 0 < len(cand) < 3:
                continue
            starts = [i for i in range(len(ids) - len(cand) + 1) if ids[i : i + len(cand)] == cand]
            if len(starts) == 1:
                return starts[0], starts[0] + len(cand)
        return None

    def _get_hist_template_parts(self, n_hist: int) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._hist_templates.get(n_hist)
        if cached is not None:
            return cached
        sentinel = "RUNWU_TEMPLATE_SENTINEL_TOKEN_STRING"
        cur = Image.new("RGB", self.image_size)
        hist = [Image.new("RGB", self.history_llm_size) for _ in range(n_hist)]
        text = self.proc.apply_chat_template(
            build_vlm_messages(sentinel, cur, hist, self.history_period_s),
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = self.proc(
            text=[text],
            images=hist + [cur],
            return_tensors="pt",
            padding=False,
            images_kwargs=self.history_images_kwargs,
        )
        full_ids = enc["input_ids"][0]
        full_list = full_ids.tolist()
        body = f"Instruction: {sentinel}\n{QUESTION}"
        body_ids = self.tok(body, add_special_tokens=False)["input_ids"]
        body_len = len(body_ids)
        start_idx = None
        for i in range(len(full_list) - body_len + 1):
            if full_list[i : i + body_len] == body_ids:
                start_idx = i
                break
        if start_idx is None:
            raise RuntimeError(f"Could not locate instruction body in chat template for n_hist={n_hist}")
        parts = (full_ids[:start_idx].clone(), full_ids[start_idx + body_len :].clone())
        self._hist_templates[n_hist] = parts
        return parts

    def prompt(self, instruction: str, n_hist: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        n_hist = int(n_hist)
        if not 0 <= n_hist <= self.max_history:
            raise ValueError(f"n_hist={n_hist} outside [0, {self.max_history}]")
        key = (instruction, n_hist)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        cur = Image.new("RGB", self.image_size)
        hist = [Image.new("RGB", self.history_llm_size) for _ in range(n_hist)]
        text = self.proc.apply_chat_template(
            build_vlm_messages(instruction, cur, hist, self.history_period_s),
            tokenize=False,
            add_generation_prompt=True,
        )
        enc = self.proc(
            text=[text],
            images=hist + [cur],
            return_tensors="pt",
            padding=False,
            images_kwargs=self.history_images_kwargs,
        )
        ids = enc["input_ids"][0]
        n_pad = int((ids == self.image_token_id).sum())
        want = n_hist * self.tokens_per_history_frame + self.tokens_per_image
        if n_pad != want:
            raise RuntimeError(f"prompt expanded to {n_pad} image tokens, expected {want}")
        span = self._find_span(ids.tolist(), instruction)
        if span is None:
            raise RuntimeError(f"instruction tokens not found inside prompt: {instruction!r}")
        result = (ids, torch.arange(span[0], span[1], dtype=torch.long))
        self._cache[key] = result
        return result

    def prompt_uncached_fast(self, instruction: str, n_hist: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        n_hist = int(n_hist)
        if not 0 <= n_hist <= self.max_history:
            raise ValueError(f"n_hist={n_hist} outside [0, {self.max_history}]")
        prefix_ids, tail_ids = self._get_hist_template_parts(n_hist)
        body_text = f"Instruction: {instruction}\n{QUESTION}"
        body_ids = torch.tensor(self.tok(body_text, add_special_tokens=False)["input_ids"], dtype=torch.long)
        ids = torch.cat([prefix_ids, body_ids, tail_ids], dim=0)
        n_pad = int((ids == self.image_token_id).sum())
        want = n_hist * self.tokens_per_history_frame + self.tokens_per_image
        if n_pad != want:
            raise RuntimeError(f"fast prompt image tokens {n_pad} != expected {want} (K={n_hist})")
        span = self._find_span(ids.tolist(), instruction)
        if span is None:
            raise RuntimeError(f"instruction tokens not found inside prompt: {instruction!r}")
        return ids, torch.arange(span[0], span[1], dtype=torch.long)

    def image_inputs(self, pil_image: Image.Image, history: Sequence[Image.Image] = ()):
        ip = self.proc.image_processor
        history_list = list(history)
        pvs, grids, grids_llm = [], [], []
        if history_list:
            for im in history_list:
                if im.size != self.history_image_size:
                    raise ValueError(f"history frame is {im.size}, codec expects {self.history_image_size}")
            out = ip(images=history_list, return_tensors="pt", **self.history_images_kwargs)
            if out["image_grid_thw"].tolist() != [self.history_vit_grid] * len(history_list):
                raise RuntimeError(
                    f"history ViT grid drifted: {out['image_grid_thw'].tolist()[:2]} vs {self.history_vit_grid}"
                )
            pvs.append(out["pixel_values"])
            grids.append(out["image_grid_thw"])
            grids_llm.append(self.history_llm_grid.repeat(len(history_list), 1))
        if pil_image.size != self.image_size:
            raise ValueError(f"current frame is {pil_image.size}, codec expects {self.image_size}")
        out = ip(images=[pil_image], return_tensors="pt")
        pvs.append(out["pixel_values"])
        grids.append(out["image_grid_thw"])
        grids_llm.append(out["image_grid_thw"])
        is_hist = torch.tensor([True] * len(history_list) + [False], dtype=torch.bool)
        return (
            torch.cat(pvs, dim=0),
            torch.cat(grids, dim=0),
            torch.cat(grids_llm, dim=0),
            is_hist,
        )

    def encode_sample(
        self,
        instruction: str,
        pil_image: Image.Image,
        history: Sequence[Image.Image] = (),
        *,
        allow_cache: bool = True,
    ) -> dict[str, Any]:
        history_list = list(history)
        inst_clean = instruction.strip()
        if allow_cache:
            p_ids, instr_pos = self.prompt(inst_clean, len(history_list))
        else:
            p_ids, instr_pos = self.prompt_uncached_fast(inst_clean, len(history_list))
        pixel_values, grid, grid_llm, is_hist = self.image_inputs(pil_image, history_list)
        n_llm_tok = self._count_tokens(grid_llm)
        n_pad = int((p_ids == self.image_token_id).sum())
        if n_llm_tok != n_pad:
            raise RuntimeError(f"language-tower image tokens {n_llm_tok} != prompt placeholders {n_pad}")
        return {
            "input_ids": p_ids,
            "prompt_len": int(p_ids.numel()),
            "instr_pos": instr_pos.clone(),
            "pixel_values": pixel_values,
            "image_grid_thw": grid,
            "image_grid_thw_llm": grid_llm,
            "image_is_hist": is_hist,
            "n_images": len(history_list) + 1,
            "mm_token_type_ids": (p_ids == self.image_token_id).long(),
            "pad_id": self.pad_id,
        }


def collate_vlm(items: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
    pad_id = items[0]["pad_id"]
    max_len = max(x["input_ids"].numel() for x in items)
    max_instr = max(x["instr_pos"].numel() for x in items)

    def _pad1(t: torch.Tensor, n: int, v: int) -> torch.Tensor:
        return torch.cat([t, torch.full((n - t.numel(),), v, dtype=t.dtype)])

    return {
        "input_ids": torch.stack([_pad1(x["input_ids"], max_len, pad_id) for x in items]),
        "attention_mask": torch.stack([_pad1(torch.ones_like(x["input_ids"]), max_len, 0) for x in items]),
        "mm_token_type_ids": torch.stack([_pad1(x["mm_token_type_ids"], max_len, 0) for x in items]),
        "prompt_len": torch.tensor([x["prompt_len"] for x in items], dtype=torch.long),
        "instr_pos": torch.stack([_pad1(x["instr_pos"], max_instr, -1) for x in items]),
        "n_images": torch.tensor([int(x["n_images"]) for x in items], dtype=torch.long),
        "pixel_values": torch.cat([x["pixel_values"] for x in items], dim=0),
        "image_grid_thw": torch.cat([x["image_grid_thw"] for x in items], dim=0),
        "image_grid_thw_llm": torch.cat([x["image_grid_thw_llm"] for x in items], dim=0),
        "image_is_hist": torch.cat([x["image_is_hist"] for x in items], dim=0),
    }


# --------------------------------------------------------------------------- neural network modules


class ActionPatchModel(nn.Module):
    def __init__(self, transformer: Any, action_dim: int = 80, state_dim: int = 80, action_scale: float = 1.0):
        super().__init__()
        self.transformer = transformer
        self.proprio_encoder = nn.Linear(
            state_dim,
            transformer.config.joint_attention_dim,
            dtype=next(transformer.parameters()).dtype,
        )
        self.action_dim = action_dim
        self.action_scale = action_scale
        self.repeats = 128 // action_dim

    def encode_action(self, action: torch.Tensor) -> torch.Tensor:
        repeated = action.repeat_interleave(self.repeats, dim=-1) * self.action_scale
        return F.pad(repeated, (0, 128 - repeated.shape[-1]))

    def decode_action(self, tokens: torch.Tensor) -> torch.Tensor:
        used = tokens[..., : self.action_dim * self.repeats]
        return used.unflatten(-1, (self.action_dim, self.repeats)).mean(-1) / self.action_scale

    def pack_state(self, context: torch.Tensor, text_mask: torch.Tensor, state: torch.Tensor):
        batch, length, dim = context.shape
        counts = text_mask.sum(1)
        valid_rank = text_mask.long().cumsum(1) - 1
        invalid_rank = (~text_mask).long().cumsum(1) - 1
        destinations = torch.where(text_mask, valid_rank, counts[:, None] + 1 + invalid_rank)
        packed = context.new_zeros(batch, length + 1, dim)
        packed.scatter_(1, destinations[..., None].expand(batch, length, dim), context)
        packed[torch.arange(batch, device=context.device), counts] = self.proprio_encoder(state)
        mask = torch.arange(length + 1, device=context.device)[None] <= counts[:, None]
        return packed, mask

    @staticmethod
    def attention_mask(text_mask: torch.Tensor, condition_length: int, noisy_length: int, condition_image_mask: torch.Tensor):
        batch, text_length = text_mask.shape
        prefix = text_length + condition_length
        total = prefix + noisy_length
        mask = torch.ones(batch, 1, total, total, dtype=torch.bool, device=text_mask.device)
        mask[:, :, :prefix, prefix:] = False
        mask[:, :, :, :text_length] &= text_mask[:, None, None, :]
        mask[:, :, :, text_length:prefix] &= condition_image_mask[:, None, None, :]
        return mask

    @staticmethod
    def image_ids(height: int, width: int, time: float, device: torch.device) -> torch.Tensor:
        ids = torch.zeros(height, width, 4, device=device)
        ids[..., 0] = time
        ids[..., 1] = torch.arange(height, device=device)[:, None]
        ids[..., 2] = torch.arange(width, device=device)[None, :]
        return ids.reshape(-1, 4)

    def forward(
        self,
        reference: torch.Tensor,
        noisy_image: torch.Tensor,
        noisy_action: torch.Tensor,
        context: torch.Tensor,
        text_mask: torch.Tensor,
        state: torch.Tensor,
        timestep: torch.Tensor,
        *,
        reference_ids: torch.Tensor,
        target_ids: torch.Tensor,
        condition_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        horizon = noisy_action.shape[1]
        action_ids = reference_ids.new_zeros(horizon, 4)
        action_ids[:, 0] = 20
        action_ids[:, 3] = torch.arange(horizon, device=reference.device)
        image_ids = torch.cat([reference_ids, target_ids, action_ids])

        context, text_mask = self.pack_state(context, text_mask, state)
        text_ids = image_ids.new_zeros(context.shape[1], 4)
        text_ids[:, 3] = torch.arange(context.shape[1], device=reference.device)

        clean_length = reference.shape[1]
        mask = self.attention_mask(text_mask, clean_length, noisy_image.shape[1] + horizon, condition_mask)
        prediction = self.transformer(
            hidden_states=torch.cat([reference, noisy_image, self.encode_action(noisy_action)], dim=1),
            encoder_hidden_states=context,
            timestep=timestep / 1000,
            img_ids=image_ids,
            txt_ids=text_ids,
            joint_attention_kwargs={"attention_mask": mask},
            return_dict=False,
        )[0]
        end = clean_length + noisy_image.shape[1]
        return prediction[:, clean_length:end], self.decode_action(prediction[:, end:])


class VideoVAE(nn.Module):
    def __init__(self, vae: Any):
        super().__init__()
        self.vae = vae
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """[B, 3, T, H, W] in [-1, 1] -> [B, 128, T, H/16, W/16]."""
        from diffusers import Flux2KleinPipeline

        batch, _, frames, height, width = video.shape
        images = video.permute(0, 2, 1, 3, 4).reshape(batch * frames, 3, height, width)
        images = images.to(device=self.vae.device, dtype=self.vae.dtype)
        latent = Flux2KleinPipeline._patchify_latents(self.vae.encode(images).latent_dist.mode())
        latent = F.batch_norm(
            latent,
            self.vae.bn.running_mean,
            self.vae.bn.running_var,
            training=False,
            eps=self.vae.config.batch_norm_eps,
        )
        return latent.unflatten(0, (batch, frames)).permute(0, 2, 1, 3, 4)


class LoRALinear(nn.Module):
    """Pure-PyTorch FP32 LoRA linear wrapper (independent of external peft version)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scaling = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(
            torch.zeros(rank, base.in_features, dtype=torch.float32, device=base.weight.device),
            requires_grad=False,
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device),
            requires_grad=False,
        )

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        update = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B) * self.scaling
        return (base_out.to(update.dtype) + update).to(x.dtype)


class VLPromptEncoder(nn.Module):
    """History + current frame + instruction Qwen3-VL feature encoder for the FLUX.2 text stream."""

    def __init__(
        self,
        vl_path: str | Path,
        *,
        qwen_layers: Sequence[int] = (9, 18, 27),
        summary_layers: Sequence[int] = (18, 27, 36),
        lora_rank: int = 64,
        lora_alpha: float = 128.0,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
    ) -> None:
        super().__init__()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        vl_str = str(vl_path)
        local_only = Path(vl_str).expanduser().is_dir()
        self.processor = AutoProcessor.from_pretrained(vl_str, local_files_only=local_only)
        self.tok = self.processor.tokenizer
        self.tok.padding_side = "left"
        self.merge_size = int(getattr(self.processor.image_processor, "merge_size", 2))

        full = Qwen3VLForConditionalGeneration.from_pretrained(
            vl_str,
            dtype=torch_dtype,
            attn_implementation=attn_implementation,
            local_files_only=local_only,
        )
        full.requires_grad_(False)

        self.lora_modules: dict[str, LoRALinear] = {}
        for idx, layer in enumerate(full.model.language_model.layers):
            for parent_name, parent in list(layer.named_modules()):
                for child_name, child in list(parent.named_children()):
                    if child_name in _LORA_TARGETS and isinstance(child, nn.Linear):
                        wrapped = LoRALinear(child, int(lora_rank), float(lora_alpha))
                        setattr(parent, child_name, wrapped)
                        key = f"layers.{idx}.{parent_name}.{child_name}" if parent_name else f"layers.{idx}.{child_name}"
                        self.lora_modules[key] = wrapped

        self.vl_model = full.to(device).eval()
        self.qwen_layers = tuple(int(k) for k in qwen_layers)
        self.summary_layers = tuple(int(k) for k in summary_layers)
        self.text_layout = TEXT_LAYOUT
        self.device = device
        self.torch_dtype = torch_dtype

    @property
    def vl(self) -> Any:
        return self.vl_model.model

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for name, mod in self.lora_modules.items():
            out[f"{name}.lora_A"] = mod.lora_A.detach().cpu().to(torch.float32).clone()
            out[f"{name}.lora_B"] = mod.lora_B.detach().cpu().to(torch.float32).clone()
        return out

    def enable_lora_training(self, *, init_if_zero: bool = True) -> list[nn.Parameter]:
        """Freeze base Qwen3-VL weights and enable gradients on FP32 LoRA parameters only."""
        self.vl_model.requires_grad_(False)
        params: list[nn.Parameter] = []
        has_nonzero = any(
            float(mod.lora_A.detach().abs().max().item()) > 0.0
            or float(mod.lora_B.detach().abs().max().item()) > 0.0
            for mod in self.lora_modules.values()
        )
        for mod in self.lora_modules.values():
            if init_if_zero and not has_nonzero:
                nn.init.kaiming_uniform_(mod.lora_A, a=5.0**0.5)
                nn.init.zeros_(mod.lora_B)
            mod.lora_A.requires_grad_(True)
            mod.lora_B.requires_grad_(True)
            params.append(mod.lora_A)
            params.append(mod.lora_B)
        return params

    def load_lora_weights(self, adapters: dict[str, torch.Tensor]) -> int:
        expected: dict[str, nn.Parameter] = {}
        for name, mod in self.lora_modules.items():
            expected[f"{name}.lora_A"] = mod.lora_A
            expected[f"{name}.lora_B"] = mod.lora_B
        if set(adapters) != set(expected):
            raise ValueError(
                f"Prepared VLM adapter keys do not match encoder: got {len(adapters)}, expected {len(expected)}"
            )
        with torch.no_grad():
            for key, param in expected.items():
                val = adapters[key]
                if val.dtype != torch.float32 or val.shape != param.shape or not torch.isfinite(val).all():
                    raise ValueError(f"Invalid VLM adapter tensor: {key}")
                param.copy_(val.to(device=param.device, dtype=param.dtype))
        return len(adapters)

    def _image_token_counts(self, grid: torch.Tensor) -> list[int]:
        return ((grid[:, 0] * grid[:, 1] * grid[:, 2]) // (self.merge_size**2)).tolist()

    def _pool_history(self, feats: torch.Tensor, vb: dict[str, torch.Tensor]) -> torch.Tensor:
        m = self.merge_size
        chunks = list(feats.split(self._image_token_counts(vb["image_grid_thw"]), dim=0))
        is_hist = vb["image_is_hist"].tolist()
        hist_idx = [i for i, h in enumerate(is_hist) if h]
        if not hist_idx:
            return feats
        g_act = vb["image_grid_thw"].tolist()
        g_llm = vb["image_grid_thw_llm"].tolist()
        ref_act, ref_llm = g_act[hist_idx[0]], g_llm[hist_idx[0]]
        t, h_dim, w_dim = ref_act[0], ref_act[1] // m, ref_act[2] // m
        th, tw = ref_llm[1] // m, ref_llm[2] // m
        x = torch.stack([chunks[i] for i in hist_idx], dim=0)
        n, _, d = x.shape
        x = x.reshape(n * t, h_dim, w_dim, d).permute(0, 3, 1, 2)
        x = F.adaptive_avg_pool2d(x.float(), (th, tw)).to(feats.dtype)
        x = x.permute(0, 2, 3, 1).reshape(n, t * th * tw, d)
        for j, i in enumerate(hist_idx):
            chunks[i] = x[j]
        return torch.cat(chunks, dim=0)

    def _gather_text(self, hs: tuple[torch.Tensor, ...], vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        pos = vb["instr_pos"]
        valid = pos >= 0
        feats = torch.cat([hs[k] for k in self.qwen_layers], dim=-1)
        text = torch.gather(feats, 1, pos.clamp(min=0).unsqueeze(-1).expand(-1, -1, feats.shape[-1]))
        text = text * valid.unsqueeze(-1).to(text.dtype)
        batch = int(pos.shape[0])
        last = (vb["prompt_len"] - 1).clamp(min=0).to(pos.device)
        rows = torch.arange(batch, device=pos.device)
        summary = torch.cat([hs[k][rows, last] for k in self.summary_layers], dim=-1)
        text = torch.cat([text, summary.unsqueeze(1).to(text.dtype)], dim=1)
        valid = torch.cat([valid, torch.ones(batch, 1, dtype=torch.bool, device=pos.device)], dim=1)
        return text, valid

    def _forward_vlm_impl(self, vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        vl = self.vl
        input_ids, attention_mask = vb["input_ids"], vb["attention_mask"]
        with torch.no_grad():
            inputs_embeds = vl.get_input_embeddings()(input_ids)
            vision = vl.get_image_features(vb["pixel_values"].to(vl.dtype), vb["image_grid_thw"])
            if hasattr(vision, "pooler_output"):
                image_embeds, deepstack = vision.pooler_output, vision.deepstack_features
            else:
                image_embeds, deepstack = vision[0], vision[1]
            if isinstance(image_embeds, (list, tuple)):
                image_embeds = torch.cat(list(image_embeds), dim=0)
            image_embeds = self._pool_history(image_embeds, vb)
            if deepstack is not None:
                deepstack = [
                    self._pool_history(torch.cat(list(d), 0) if isinstance(d, (list, tuple)) else d, vb)
                    for d in deepstack
                ]
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = vl.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)
            visual_pos_masks = image_mask[..., 0]
            position_ids, _ = vl.get_rope_index(
                input_ids,
                mm_token_type_ids=vb["mm_token_type_ids"],
                image_grid_thw=vb["image_grid_thw_llm"],
                video_grid_thw=None,
                attention_mask=attention_mask,
            )
            cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
        if torch.is_grad_enabled():
            inputs_embeds = inputs_embeds.detach().requires_grad_(True)
        out = vl.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            cache_position=cache_position,
            visual_pos_masks=visual_pos_masks,
            deepstack_visual_embeds=deepstack,
            output_hidden_states=True,
        )
        text, valid = self._gather_text(out.hidden_states, vb)
        return text.to(self.torch_dtype), valid

    @torch.no_grad()
    def forward_vlm(self, vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_vlm_impl(vb)

    def forward_vlm_trainable(self, vb: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_vlm_impl(vb)


# --------------------------------------------------------------------------- checkpoint verification & loading


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checkpoint_config(directory: str | Path, *, verify_checksums: bool = False) -> dict[str, Any]:
    directory = Path(directory)
    required = {"model.pt", "awomo_config.json", "dataset_stats.json"}
    sums_path = directory / "SHA256SUMS"
    if sums_path.is_file():
        checksums: dict[str, str] = {}
        for line in sums_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            digest, name = line.split(maxsplit=1)
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or name != Path(name).name or name in checksums:
                raise ValueError("Invalid checkpoint checksum manifest")
            path = directory / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Missing or indirect checkpoint file: {name}")
            if verify_checksums and _file_sha256(path) != digest:
                raise ValueError(f"Checkpoint checksum mismatch: {name}")
            checksums[name] = digest
        if not required.issubset(checksums):
            raise ValueError("Incomplete checkpoint bundle in SHA256SUMS")
    else:
        missing = [name for name in sorted(required) if not (directory / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Incomplete checkpoint directory {directory}; missing {missing}")

    config = json.loads((directory / "awomo_config.json").read_text(encoding="utf-8"))
    if config.get("vl_text_layout") != TEXT_LAYOUT:
        raise ValueError(f"Unsupported checkpoint vl_text_layout: {config.get('vl_text_layout')!r}")
    return config


def load_wam_checkpoint(
    directory: str | Path,
    *,
    qwen_path: str | Path,
    vae_path: str | Path,
    device: torch.device,
    verify_checksums: bool = False,
) -> tuple[ActionPatchModel, VLPromptEncoder, VideoVAE, dict[str, Any]]:
    from diffusers import AutoencoderKLFlux2, Flux2Transformer2DModel

    directory = Path(directory)
    meta = read_checkpoint_config(directory, verify_checksums=verify_checksums)
    payload = torch.load(directory / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or set(payload) != {"dit", "dit_config", "qwen_lora"}:
        raise ValueError("model.pt must contain exactly dit, dit_config, and qwen_lora")

    transformer = Flux2Transformer2DModel.from_config(payload["dit_config"]).to(torch.float32)
    action_model = ActionPatchModel(
        transformer,
        action_dim=int(meta.get("action_dim", 80)),
        state_dim=int(meta.get("state_dim", 80)),
        action_scale=float(meta.get("action_scale", 1.0)),
    )

    saved_dit = payload["dit"]
    current_dit = action_model.state_dict()
    if set(saved_dit) != set(current_dit):
        raise ValueError("Checkpoint DiT keys do not match constructed model")
    for name, tensor in saved_dit.items():
        if tensor.dtype != torch.float32 or tensor.shape != current_dit[name].shape or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid checkpoint DiT tensor: {name}")
    action_model.load_state_dict(saved_dit, strict=True)
    action_model.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    lora_cfg = meta.get("vl_lora") or {}
    vl_encoder = VLPromptEncoder(
        qwen_path,
        qwen_layers=meta.get("condition_layers", (9, 18, 27)),
        summary_layers=meta.get("summary_layers", (18, 27, 36)),
        lora_rank=int(lora_cfg.get("rank", 64)),
        lora_alpha=float(lora_cfg.get("alpha", 128)),
        device=str(device),
        torch_dtype=torch.bfloat16,
    )
    vl_encoder.load_lora_weights(payload["qwen_lora"])
    vl_encoder.eval().requires_grad_(False)

    vae_str = str(vae_path)
    vae_local = Path(vae_str).expanduser().is_dir()
    vae_raw = AutoencoderKLFlux2.from_pretrained(vae_str, torch_dtype=torch.bfloat16, local_files_only=vae_local)
    vae = VideoVAE(vae_raw).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    return action_model, vl_encoder, vae, meta
