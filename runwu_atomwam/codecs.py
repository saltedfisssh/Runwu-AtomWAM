"""Observation mosaic codecs, state/action normalizers, and VLM prompt encoding for Runwu-AtomWAM."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .history import NUM_HISTORY_SLOTS

ACTIVE_ACTION_INDICES = (0, 1, 2, 3, 4, 5, 16, 29, 30, 31, 32, 33, 34, 45)
GRIPPER_INDICES = (6, 13)

QUESTION = "What should the robot do now? Answer with one short imperative sentence."
TEXT_LAYOUT = "prefix_v2"
_MAX_LONGEST_EDGE = 16777216
_GRIPPER_SEMANTICS = ("open_is_one", "closed_is_one")


def clean_text(text: Any) -> str:
    """Normalize arbitrary whitespace in instruction strings."""
    if text is None:
        return ""
    return " ".join(str(text).split())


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
            frame = np.ascontiguousarray(np.flip(frame, axis=-1))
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


# --------------------------------------------------------------------------- normalization & gripper mapping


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


def save_dataset_stats_to_json(stats: dict[str, Any], file_path: str | Path) -> Path:
    """Serialize numeric stats dict (tensors/ndarrays/lists) to `dataset_stats.json`."""

    def _to_plain(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _to_plain(v) for k, v in obj.items()}
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().tolist()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (list, tuple)):
            return [_to_plain(item) for item in obj]
        return obj

    out_path = Path(file_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(_to_plain(stats), indent=2) + "\n", encoding="utf-8")
    return out_path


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


def build_vlm_messages(
    instruction: str,
    image: Image.Image,
    history: Sequence[Image.Image] = (),
    period_s: float = 1.0,
    *,
    multi_scale: bool = True,
) -> list[dict[str, Any]]:
    history_list = list(history)
    content: list[dict[str, Any]] = []
    if history_list:
        header = (
            f"Past {len(history_list)} frames, oldest first:"
            if multi_scale
            else f"Past {len(history_list)} frames, {period_s:g} s apart, oldest first:"
        )
        content.append({"type": "text", "text": header})
        content.extend({"type": "image", "image": h} for h in history_list)
        content.append({"type": "text", "text": "Current frame:"})
    content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": f"Instruction: {instruction}\n{QUESTION}"})
    return [{"role": "user", "content": content}]


class VLMPromptCodec:
    """Tokenizer/image-processor codec with bounded LRU cache and multi-scale history header."""

    def __init__(
        self,
        processor: Any,
        image_size: tuple[int, int] = (448, 448),
        history_image_size: tuple[int, int] = (448, 448),
        history_pool: tuple[int, int] = (4, 4),
        history_period_s: float = 1.0,
        max_history: int = NUM_HISTORY_SLOTS,
        multi_scale_history: bool = True,
        cache_maxsize: int = 16384,
    ) -> None:
        self.proc = processor
        self.tok = processor.tokenizer
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.history_image_size = (int(history_image_size[0]), int(history_image_size[1]))
        self.history_pool = (int(history_pool[0]), int(history_pool[1]))
        self.history_period_s = float(history_period_s)
        self.max_history = int(max_history)
        self.multi_scale_history = bool(multi_scale_history)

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
            build_vlm_messages(
                sentinel, cur, hist, self.history_period_s, multi_scale=self.multi_scale_history
            ),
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
            build_vlm_messages(
                instruction, cur, hist, self.history_period_s, multi_scale=self.multi_scale_history
            ),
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
