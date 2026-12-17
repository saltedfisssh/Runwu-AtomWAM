"""Foreground masking, affine color calibration, and hybrid compositing for offline R2W2R."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur on a `[H, W]` float32 array using PyTorch (zero OpenCV dependency)."""
    if sigma <= 1e-4:
        return arr.astype(np.float32, copy=True)
    radius = max(1, int(round(3.0 * float(sigma))))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (xs / float(sigma)) ** 2)
    kernel = kernel / kernel.sum()
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).unsqueeze(0).unsqueeze(0)
    t = F.pad(t, (radius, radius, 0, 0), mode="reflect")
    t = F.conv2d(t, kernel.view(1, 1, 1, -1))
    t = F.pad(t, (0, 0, radius, radius), mode="reflect")
    t = F.conv2d(t, kernel.view(1, 1, -1, 1))
    return t[0, 0].numpy()


def _binary_dilate(mask: np.ndarray, radius: int = 2) -> np.ndarray:
    k = 2 * int(radius) + 1
    t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    return (F.max_pool2d(t, kernel_size=k, stride=1, padding=int(radius))[0, 0].numpy() > 0.5)


def _binary_erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    return ~_binary_dilate(~mask, radius=radius)


def apply_affine_rgb_inplace(
    img_f: np.ndarray,
    mask: np.ndarray,
    gain: tuple[float, float, float],
    bias: tuple[float, float, float],
) -> None:
    if not mask.any():
        return
    g = np.asarray(gain, dtype=np.float32)
    b = np.asarray(bias, dtype=np.float32)
    img_f[mask] = img_f[mask] * g + b


@dataclass
class ColorCalibrationConfig:
    """Affine RGB calibration parameters aligning simulated foregrounds and wrists to real cameras."""

    head_class_gain_bias: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = field(
        default_factory=dict
    )
    wrist_left_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    wrist_left_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wrist_right_gain: tuple[float, float, float] = (1.0, 1.0, 1.0)
    wrist_right_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    shadow_strength: float = 0.85
    shadow_min: float = 0.50
    shadow_max: float = 1.15
    shadow_blur_sigma: float = 2.0
    fg_feather_sigma: float = 0.65
    upper_wall_lock_y: int = 72

    @classmethod
    def from_json(cls, path: str | Path) -> ColorCalibrationConfig:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        head_map: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
        for cname, spec in (raw.get("head_class_gain_bias") or {}).items():
            head_map[str(cname)] = (
                tuple(float(v) for v in spec["gain"]),
                tuple(float(v) for v in spec["bias"]),
            )
        return cls(
            head_class_gain_bias=head_map,
            wrist_left_gain=tuple(float(v) for v in raw.get("wrist_left_gain", (1.0, 1.0, 1.0))),
            wrist_left_bias=tuple(float(v) for v in raw.get("wrist_left_bias", (0.0, 0.0, 0.0))),
            wrist_right_gain=tuple(float(v) for v in raw.get("wrist_right_gain", (1.0, 1.0, 1.0))),
            wrist_right_bias=tuple(float(v) for v in raw.get("wrist_right_bias", (0.0, 0.0, 0.0))),
            shadow_strength=float(raw.get("shadow_strength", 0.85)),
            shadow_min=float(raw.get("shadow_min", 0.50)),
            shadow_max=float(raw.get("shadow_max", 1.15)),
            shadow_blur_sigma=float(raw.get("shadow_blur_sigma", 2.0)),
            fg_feather_sigma=float(raw.get("fg_feather_sigma", 0.65)),
            upper_wall_lock_y=int(raw.get("upper_wall_lock_y", 72)),
        )


def compute_depth_diff_foreground_mask(
    depth_current: np.ndarray,
    depth_empty: np.ndarray,
    *,
    delta_threshold_m: float = 0.008,
    min_valid_depth_m: float = 0.05,
) -> np.ndarray:
    """Compute foreground mask where current simulated scene is closer than the empty background depth."""
    cur = np.asarray(depth_current, dtype=np.float32)
    emp = np.asarray(depth_empty, dtype=np.float32)
    valid = np.isfinite(cur) & np.isfinite(emp) & (cur > min_valid_depth_m) & (emp > min_valid_depth_m)
    return valid & ((emp - cur) > float(delta_threshold_m))


def split_robot_light_dark(rgb_u8: np.ndarray, robot_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a robot mask into light-colored shell and dark-colored actuator pixels."""
    lum = rgb_u8.astype(np.float32).mean(axis=2)
    light_m = robot_mask & (lum >= 95.0)
    return light_m, robot_mask & (~light_m)


class HybridCompositor:
    """Composite simulated foregrounds and cast shadows onto a static real background plate."""

    def __init__(
        self,
        calibration: ColorCalibrationConfig | None = None,
        *,
        bg_head_rgb: np.ndarray | None = None,
        empty_render_rgb: np.ndarray | None = None,
        exposure: float = 1.0,
    ) -> None:
        self.calib = calibration if calibration is not None else ColorCalibrationConfig()
        self.bg_head_f: np.ndarray | None = (
            np.asarray(bg_head_rgb, dtype=np.float32) if bg_head_rgb is not None else None
        )
        self.empty_render_f: np.ndarray | None = (
            np.asarray(empty_render_rgb, dtype=np.float32) if empty_render_rgb is not None else None
        )
        self.exposure = float(exposure)

    def load_background_plate(self, path: str | Path, size_wh: tuple[int, int] | None = None) -> None:
        img = Image.open(Path(path)).convert("RGB")
        if size_wh is not None and img.size != size_wh:
            img = img.resize(size_wh, Image.Resampling.BILINEAR)
        self.bg_head_f = np.asarray(img, dtype=np.float32)

    def composite_head(
        self,
        raw_head_u8: np.ndarray,
        fg_mask: np.ndarray,
        *,
        class_masks: dict[str, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Composite `raw_head_u8` onto `bg_head_f` with shadow transfer and optional class-wise calibration."""
        raw_f = np.asarray(raw_head_u8, dtype=np.float32)
        H, W = raw_f.shape[:2]
        mask_fg = np.asarray(fg_mask, dtype=bool)
        if self.bg_head_f is None:
            out = raw_f * self.exposure
            return np.clip(np.round(out), 0, 255).astype(np.uint8)

        if self.empty_render_f is not None and self.empty_render_f.shape[:2] == (H, W):
            y_fg = 0.299 * raw_f[:, :, 0] + 0.587 * raw_f[:, :, 1] + 0.114 * raw_f[:, :, 2]
            y_emp = (
                0.299 * self.empty_render_f[:, :, 0]
                + 0.587 * self.empty_render_f[:, :, 1]
                + 0.114 * self.empty_render_f[:, :, 2]
            )
            ratio = np.clip((y_fg + 8.0) / (y_emp + 8.0), self.calib.shadow_min, self.calib.shadow_max).astype(
                np.float32
            )
            valid_bg = ~_binary_dilate(mask_fg, radius=2)
            w_bg = valid_bg.astype(np.float32)
            sig = max(0.5, float(self.calib.shadow_blur_sigma))
            num = _gaussian_blur_2d(ratio * w_bg, sig)
            den = _gaussian_blur_2d(w_bg, sig)
            shadow_map = np.where(den > 1e-4, num / np.maximum(den, 1e-4), 1.0).astype(np.float32)
            shadow_map = 1.0 + self.calib.shadow_strength * (shadow_map - 1.0)
            ys = np.arange(H, dtype=np.float32)[:, None]
            lock_y = float(self.calib.upper_wall_lock_y)
            table_w = np.clip((ys - lock_y) / 24.0, 0.0, 1.0)
            shadow_map = np.clip(1.0 + table_w * (shadow_map - 1.0), self.calib.shadow_min, self.calib.shadow_max)
        else:
            shadow_map = np.ones((H, W), dtype=np.float32)

        bg_lit = self.bg_head_f * shadow_map[:, :, None] * self.exposure
        fg_f = raw_f.copy()
        if self.calib.head_class_gain_bias and class_masks:
            if "robot" in class_masks:
                mw, mb = split_robot_light_dark(raw_head_u8, class_masks["robot"])
                if "robot_light" in self.calib.head_class_gain_bias:
                    apply_affine_rgb_inplace(fg_f, mw, *self.calib.head_class_gain_bias["robot_light"])
                if "robot_dark" in self.calib.head_class_gain_bias:
                    apply_affine_rgb_inplace(fg_f, mb, *self.calib.head_class_gain_bias["robot_dark"])
            for cname, cmask in class_masks.items():
                if cname in self.calib.head_class_gain_bias:
                    apply_affine_rgb_inplace(fg_f, cmask, *self.calib.head_class_gain_bias[cname])

        if abs(self.exposure - 1.0) > 1e-3:
            fg_f *= self.exposure

        alpha = mask_fg.astype(np.float32)
        if self.calib.fg_feather_sigma > 0.05:
            inner = _binary_erode(mask_fg, radius=1)
            blurred = _gaussian_blur_2d(alpha, float(self.calib.fg_feather_sigma))
            alpha = np.where(inner, 1.0, blurred)
        a3 = alpha[:, :, None]
        comp = fg_f * a3 + bg_lit * (1.0 - a3)
        return np.clip(np.round(comp), 0, 255).astype(np.uint8)

    def calibrate_wrist(self, cam_key: str, raw_u8: np.ndarray, *, target_wh: tuple[int, int] | None = None) -> np.ndarray:
        """Apply calibrated per-camera affine RGB alignment to a wrist view."""
        arr = np.asarray(raw_u8, dtype=np.uint8)
        if target_wh is not None and (arr.shape[1], arr.shape[0]) != target_wh:
            arr = np.asarray(Image.fromarray(arr).resize(target_wh, Image.Resampling.BICUBIC), dtype=np.uint8)
        img_f = arr.astype(np.float32)
        if cam_key == "cam_left_wrist":
            g, b = self.calib.wrist_left_gain, self.calib.wrist_left_bias
        else:
            g, b = self.calib.wrist_right_gain, self.calib.wrist_right_bias
        img_f = img_f * np.asarray(g, dtype=np.float32)[None, None, :] + np.asarray(b, dtype=np.float32)[None, None, :]
        if abs(self.exposure - 1.0) > 1e-3:
            img_f *= self.exposure
        return np.clip(np.round(img_f), 0, 255).astype(np.uint8)
