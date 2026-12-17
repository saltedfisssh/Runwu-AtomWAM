"""Tri-camera geometrically-consistent online visual augmentation for Runwu-AtomWAM.

Pure stdlib + `numpy` + `PIL` + `torch` implementation providing:
  - Shared world-space `(X, Y)` tabletop texture LUT projected simultaneously into head and dual wrist cameras
    using analytical ARX X5 forward kinematics and calibrated camera extrinsics/intrinsics.
  - Analytical dual-arm / gripper capsule depth buffer and wood chromaticity gate for foreground protection.
  - Multi-view 3D peripheral clutter synchronized in world space across head and wrist views.
  - Luminance-normalized, hue-bounded ambient bounce tint, directional lighting, and glossy sheen.
  - Clip-consistent photometric bridge augmentation shared across VAE tensors and VLM PIL frames.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
import torch

# Hero-top mosaic geometry (`[1120, 960, 3]`)
HEAD_W = 960
HEAD_H = 736
MOSAIC_H = 1120
WRIST_TILE_W = 480
WRIST_TILE_H = 384
SUB_W = 480
SUB_H = 368
ROB_W = 240
ROB_H = 184
WR_W = 120
WR_H = 96
HEAD_Y_SPLIT = float(HEAD_H) / float(MOSAIC_H)

MAX_ALLOWED_HUE_DEG = 3.0
MAX_FG_BOUNCE_CH_DEV = 0.016

# World-space tabletop LUT covering `[-0.75, +0.75] x [-0.55, +0.55]` meters
LUT_X_MIN = -0.75
LUT_X_MAX = 0.75
LUT_Y_MIN = -0.55
LUT_Y_MAX = 0.55
LUT_W = 320
LUT_H = 240

TABLE_SLAB_X_ABS = 0.708
TABLE_SLAB_Y_MIN = -0.508
TABLE_SLAB_Y_MAX = 0.508

# Wrist tile effective intrinsics inside the 480x384 mosaic tile
WRIST_TILE_FX = 302.743975184125
WRIST_TILE_FY = 317.633023144000
WRIST_TILE_CX = 240.0
WRIST_TILE_CY = 192.0

WR_FX = WRIST_TILE_FX * (float(WR_W) / float(WRIST_TILE_W))
WR_FY = WRIST_TILE_FY * (float(WR_H) / float(WRIST_TILE_H))
WR_CX = WRIST_TILE_CX * (float(WR_W) / float(WRIST_TILE_W))
WR_CY = WRIST_TILE_CY * (float(WR_H) / float(WRIST_TILE_H))

_LUM_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

DEFAULT_T_WORLD_LEFT_BASE = np.array(
    [
        [-0.0003018329, -0.9999999544, -1.190303e-07, -0.3000000173],
        [0.9999999544, -0.0003018329, 1.229842e-07, -0.4500000319],
        [-1.230202e-07, -1.189932e-07, 1.0, 0.7650000105],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DEFAULT_T_WORLD_RIGHT_BASE = np.array(
    [
        [-0.0003014171, -0.9999999546, 5.069610e-08, 0.3000000028],
        [0.9999999546, -0.0003014171, -4.269110e-08, -0.4500000156],
        [4.270638e-08, 5.068323e-08, 1.0, 0.7649999720],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DEFAULT_T_LINK6_WRIST_CAM_LEFT = np.array(
    [
        [-7.063191280983969e-06, 0.5000293885395379, -0.8660084356095425, 0.08484203939038346],
        [-0.9999999999750536, -3.5888498660192544e-06, 6.083844753059647e-06, -1.9882498874935204e-07],
        [-6.587308630512378e-08, 0.8660084356309102, 0.5000293885524127, 0.05093969216167837],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DEFAULT_T_LINK6_WRIST_CAM_RIGHT = np.array(
    [
        [-6.791045435772247e-06, 0.5000294960440219, -0.8660083735391029, 0.084842059476182],
        [-0.999999999976905, -3.1647266502676796e-06, 6.014478523067024e-06, -1.537285574923798e-07],
        [2.6673688575257204e-07, 0.8660083735599476, 0.5000294960539655, 0.05093968337898822],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

DEFAULT_K_HEAD = np.array(
    [[288.13254097, 0.0, 320.0], [0.0, 288.13254097, 240.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

DEFAULT_E_HEAD = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.86602534, -0.50000011, -0.41],
        [0.0, 0.50000011, 0.86602534, 1.30799997],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass
class RobotCameraGeometry:
    """Calibrated dual-arm ARX X5 and tri-camera scene geometry defaults."""

    z_table: float = 0.7660
    K_head: np.ndarray = field(default_factory=lambda: DEFAULT_K_HEAD.copy())
    E_head: np.ndarray = field(default_factory=lambda: DEFAULT_E_HEAD.copy())
    T_left_base: np.ndarray = field(default_factory=lambda: DEFAULT_T_WORLD_LEFT_BASE.copy())
    T_right_base: np.ndarray = field(default_factory=lambda: DEFAULT_T_WORLD_RIGHT_BASE.copy())
    T_link6_wrist_cam_left: np.ndarray = field(default_factory=lambda: DEFAULT_T_LINK6_WRIST_CAM_LEFT.copy())
    T_link6_wrist_cam_right: np.ndarray = field(default_factory=lambda: DEFAULT_T_LINK6_WRIST_CAM_RIGHT.copy())
    default_table_rgb_med: tuple[float, float, float] = (128.0, 92.0, 74.0)


# --------------------------------------------------------------------------- Analytical ARX X5 FK (Pure NumPy)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _se3(R: np.ndarray, t: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


_RX_PI = _rot_x(3.1416)
_RX_NEG_PI = _rot_x(-3.1416)


def arx5_arm_fk_full(
    q6: np.ndarray,
    grip_01: float,
    T_world_base: np.ndarray,
    *,
    finger_radius_pad_m: float = 0.0,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, float]]]:
    """Pure-NumPy ARX X5 forward kinematics returning `(T_world_link6 [4,4], capsules[10])`."""
    q = np.asarray(q6, dtype=np.float64)
    T = T_world_base.copy()
    p_base = T[:3, 3].copy()

    T = T @ _se3(_rot_z(float(q[0])), (0.0, 0.0, 0.0605))
    p_j1 = T[:3, 3].copy()

    T = T @ _se3(_rot_y(float(q[1])), (0.02, 0.0, 0.04))
    p_j2 = T[:3, 3].copy()

    T = T @ _se3(_RX_PI @ _rot_y(float(q[2])), (-0.264, 0.0, 0.0))
    p_j3 = T[:3, 3].copy()

    T = T @ _se3(_rot_y(float(q[3])), (0.245, 0.0, -0.056))
    p_j4 = T[:3, 3].copy()

    T = T @ _se3(_rot_z(float(q[4])), (0.06775, 0.0005, -0.0865))
    p_j5 = T[:3, 3].copy()

    T = T @ _se3(_RX_NEG_PI @ _rot_x(float(q[5])), (0.02895, 0.0, 0.0865))
    p_j6 = T[:3, 3].copy()
    T_link6 = T.copy()

    R6 = T_link6[:3, :3]
    stroke = float(np.clip(grip_01, 0.0, 1.0)) * 0.044
    p_tip = p_j6 + R6 @ np.array([0.145, 0.0, 0.0])
    p_fl_base = p_j6 + R6 @ np.array([0.082, 0.015 + stroke, 0.0])
    p_fl_tip = p_j6 + R6 @ np.array([0.152, 0.015 + stroke, 0.0])
    p_fr_base = p_j6 + R6 @ np.array([0.082, -(0.015 + stroke), 0.0])
    p_fr_tip = p_j6 + R6 @ np.array([0.152, -(0.015 + stroke), 0.0])
    p_cam = p_j6 + R6 @ np.array([0.085, 0.0, 0.068])

    frad = 0.015 + float(finger_radius_pad_m)
    caps = [
        (p_base, p_j1, 0.034),
        (p_j1, p_j2, 0.030),
        (p_j2, p_j3, 0.028),
        (p_j3, p_j4, 0.025),
        (p_j4, p_j5, 0.026),
        (p_j5, p_j6, 0.026),
        (p_j6, p_tip, 0.023 + float(finger_radius_pad_m) * 0.5),
        (p_fl_base, p_fl_tip, frad),
        (p_fr_base, p_fr_tip, frad),
        (p_j6, p_cam, 0.026),
    ]
    return T_link6, caps


def arx5_arm_fk_link6_T(q6: np.ndarray, T_world_base: np.ndarray) -> np.ndarray:
    """Return `4x4` `T_world_link6` pose for wrist camera extrinsic computation."""
    T_link6, _ = arx5_arm_fk_full(q6, 0.0, T_world_base)
    return T_link6


def arx5_wrist_camera_extrinsics(
    state14: np.ndarray,
    T_left_base: np.ndarray,
    T_right_base: np.ndarray,
    *,
    T_link6_wrist_cam_left: np.ndarray = DEFAULT_T_LINK6_WRIST_CAM_LEFT,
    T_link6_wrist_cam_right: np.ndarray = DEFAULT_T_LINK6_WRIST_CAM_RIGHT,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[tuple[np.ndarray, np.ndarray, float]],
    list[tuple[np.ndarray, np.ndarray, float]],
    list[tuple[np.ndarray, np.ndarray, float]],
    list[tuple[np.ndarray, np.ndarray, float]],
]:
    """Compute `(E_left, E_right, caps_l, caps_r, self_fingers_l, self_fingers_r)`."""
    s = np.asarray(state14, dtype=np.float64)
    T_l6, caps_l = arx5_arm_fk_full(s[:6], float(s[6]), T_left_base, finger_radius_pad_m=0.002)
    T_r6, caps_r = arx5_arm_fk_full(s[7:13], float(s[13]), T_right_base, finger_radius_pad_m=0.002)
    E_left = T_l6 @ T_link6_wrist_cam_left
    E_right = T_r6 @ T_link6_wrist_cam_right

    def _tight_self_fingers(T6: np.ndarray, grip_01: float) -> list[tuple[np.ndarray, np.ndarray, float]]:
        p6 = T6[:3, 3]
        R6 = T6[:3, :3]
        stroke = float(np.clip(grip_01, 0.0, 1.0)) * 0.044
        y_off = 0.014 + stroke
        return [
            (p6 + R6 @ np.array([0.104, y_off, 0.0]), p6 + R6 @ np.array([0.152, y_off, 0.0]), 0.011),
            (p6 + R6 @ np.array([0.104, -y_off, 0.0]), p6 + R6 @ np.array([0.152, -y_off, 0.0]), 0.011),
        ]

    return (
        E_left,
        E_right,
        caps_l,
        caps_r,
        _tight_self_fingers(T_l6, float(s[6])),
        _tight_self_fingers(T_r6, float(s[13])),
    )


def rasterize_capsules_depth_cam(
    caps: Sequence[tuple[np.ndarray, np.ndarray, float]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    E_cam: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    z_min: float = 0.030,
    T_cw: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy 3D near-plane-clipped capsule depth rasterizer for pinhole cameras."""
    if T_cw is None:
        T_cw = np.linalg.inv(E_cam)
    R_cw = T_cw[:3, :3]
    t_cw = T_cw[:3, 3]
    depth_buf = np.full((out_h, out_w), np.inf, dtype=np.float32)

    for p0_w, p1_w, rad_m in caps:
        p0_gl = R_cw @ p0_w + t_cw
        p1_gl = R_cw @ p1_w + t_cw
        z0 = float(-p0_gl[2])
        z1 = float(-p1_gl[2])
        if z0 <= z_min and z1 <= z_min:
            continue
        if z0 < z_min:
            alpha = (z_min - z0) / max(z1 - z0, 1e-9)
            p0_gl = p0_gl + alpha * (p1_gl - p0_gl)
            z0 = z_min
        elif z1 < z_min:
            alpha = (z_min - z1) / max(z0 - z1, 1e-9)
            p1_gl = p1_gl + alpha * (p0_gl - p1_gl)
            z1 = z_min

        u0 = fx * float(p0_gl[0]) / z0 + cx
        v0 = fy * float(-p0_gl[1]) / z0 + cy
        u1 = fx * float(p1_gl[0]) / z1 + cx
        v1 = fy * float(-p1_gl[1]) / z1 + cy
        r0 = max(1.2, min(float(out_w) * 0.45, rad_m * fx / z0))
        r1 = max(1.2, min(float(out_w) * 0.45, rad_m * fx / z1))
        rmax = max(r0, r1) + 1.0

        x_lo = max(0, int(math.floor(min(u0, u1) - rmax)))
        x_hi = min(out_w, int(math.ceil(max(u0, u1) + rmax)) + 1)
        y_lo = max(0, int(math.floor(min(v0, v1) - rmax)))
        y_hi = min(out_h, int(math.ceil(max(v0, v1) + rmax)) + 1)
        if x_hi <= x_lo or y_hi <= y_lo:
            continue

        xs = np.arange(x_lo, x_hi, dtype=np.float32) + 0.5
        ys = np.arange(y_lo, y_hi, dtype=np.float32) + 0.5
        XX, YY = np.meshgrid(xs, ys)
        du = float(u1 - u0)
        dv = float(v1 - v0)
        seg_len2 = du * du + dv * dv
        if seg_len2 < 1e-6:
            t_seg = np.zeros_like(XX)
        else:
            t_seg = np.clip(((XX - u0) * du + (YY - v0) * dv) / seg_len2, 0.0, 1.0)
        px = u0 + t_seg * du
        py = v0 + t_seg * dv
        dist2 = (XX - px) ** 2 + (YY - py) ** 2
        r_loc = r0 + t_seg * (r1 - r0)
        hit = dist2 <= (r_loc * r_loc)
        if hit.any():
            z_loc = np.maximum(0.005, (z0 + t_seg * (z1 - z0) - float(rad_m))).astype(np.float32)
            sub_d = depth_buf[y_lo:y_hi, x_lo:x_hi]
            upd = hit & (z_loc < sub_d)
            sub_d[upd] = z_loc[upd]

    return np.isfinite(depth_buf), depth_buf


# --------------------------------------------------------------------------- Procedural Shared World Tabletop LUT

ALL_MATERIAL_FAMILIES: tuple[str, ...] = (
    "wood",
    "stone",
    "fabric",
    "solid",
    "vivid_solid",
    "vivid_check",
    "vivid_stripe",
    "vivid_pattern",
)

_MATERIAL_PROBS: tuple[float, ...] = (0.18, 0.12, 0.10, 0.10, 0.16, 0.12, 0.11, 0.11)


def _fast_fbm_2d(u: np.ndarray, v: np.ndarray, rng: np.random.Generator, n_oct: int = 3) -> np.ndarray:
    acc = np.zeros_like(u, dtype=np.float32)
    amp = 0.55
    freq = float(rng.uniform(4.5, 9.5))
    norm = 0.0
    for _ in range(n_oct):
        ang = float(rng.uniform(0.0, math.pi))
        ca, sa = math.cos(ang), math.sin(ang)
        ph1 = float(rng.uniform(0.0, 2.0 * math.pi))
        ph2 = float(rng.uniform(0.0, 2.0 * math.pi))
        ru = u * ca - v * sa
        rv = u * sa + v * ca
        acc += amp * (np.sin(freq * ru + ph1) * np.cos(freq * rv * 0.73 + ph2))
        norm += amp
        freq *= float(rng.uniform(1.85, 2.25))
        amp *= 0.52
    return acc / max(norm, 1e-6)


def generate_world_tabletop_lut(
    wx_grid: np.ndarray,
    wy_grid: np.ndarray,
    rng: np.random.Generator,
    material_family: str | None = None,
) -> tuple[np.ndarray, str, bool]:
    """Generate `[H, W, 3]` float32 tabletop texture in `[0, 255]` in world `(X, Y)` coordinates."""
    H, W = wx_grid.shape
    if material_family is None:
        material_family = str(rng.choice(ALL_MATERIAL_FAMILIES, p=_MATERIAL_PROBS))

    rot = float(rng.choice([0.0, 0.25 * math.pi, 0.5 * math.pi, float(rng.uniform(-0.25, 0.25))]))
    cr, sr = math.cos(rot), math.sin(rot)
    u = (wx_grid * cr - wy_grid * sr + float(rng.uniform(-0.5, 0.5))).astype(np.float32)
    v = (wx_grid * sr + wy_grid * cr + float(rng.uniform(-0.5, 0.5))).astype(np.float32)

    if material_family == "wood":
        palettes = [
            ([214, 186, 146], [176, 142, 102]),
            ([192, 152, 106], [148, 108, 66]),
            ([168, 126, 94], [124, 86, 58]),
            ([154, 144, 134], [116, 106, 96]),
            ([182, 114, 84], [136, 74, 48]),
            ([104, 78, 64], [68, 48, 38]),
            ([205, 192, 170], [168, 152, 128]),
        ]
        c_hi, c_lo = palettes[int(rng.integers(0, len(palettes)))]
        c_hi = np.array(c_hi, dtype=np.float32) * rng.uniform(0.90, 1.08, size=3).astype(np.float32)
        c_lo = np.array(c_lo, dtype=np.float32) * rng.uniform(0.90, 1.08, size=3).astype(np.float32)
        warp = _fast_fbm_2d(u * 1.4, v * 0.45, rng, n_oct=3)
        ring_freq = float(rng.uniform(42.0, 95.0))
        grain = 0.5 + 0.5 * np.sin(ring_freq * (v + 0.032 * warp) + 2.5 * np.sin(6.0 * u))
        fine = 0.5 + 0.5 * np.sin(260.0 * v + 12.0 * warp)
        mix = np.clip(0.70 * grain + 0.30 * fine, 0.0, 1.0)
        tex = c_lo[None, None, :] + mix[..., None] * (c_hi - c_lo)[None, None, :]
        if float(rng.random()) < 0.75:
            plank_w = float(rng.uniform(0.085, 0.165))
            plank_id = np.floor(v / plank_w).astype(np.int32)
            plank_frac = (v / plank_w) - plank_id
            p_hash = np.sin(plank_id.astype(np.float32) * 12.9898 + float(rng.uniform(0, 10))) * 43758.5453
            p_jit = 0.92 + 0.16 * (p_hash - np.floor(p_hash))
            seam = (plank_frac < 0.018) | (plank_frac > 0.982)
            tex = tex * p_jit[..., None]
            tex[seam] *= 0.68
        return np.clip(tex, 20.0, 242.0).astype(np.float32), "wood", True

    if material_family == "stone":
        palettes = [
            ([226, 224, 220], [156, 158, 164]),
            ([118, 124, 130], [74, 80, 88]),
            ([210, 198, 178], [164, 148, 126]),
            ([176, 176, 174], [122, 124, 126]),
            ([196, 184, 174], [134, 118, 108]),
            ([92, 96, 102], [54, 58, 64]),
        ]
        c_hi, c_lo = palettes[int(rng.integers(0, len(palettes)))]
        c_hi = np.array(c_hi, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        c_lo = np.array(c_lo, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        turb = _fast_fbm_2d(u * 1.8, v * 1.8, rng, n_oct=3)
        if float(rng.random()) < 0.55:
            vein = np.abs(np.sin(float(rng.uniform(8.0, 18.0)) * (u + 0.55 * v) + 4.2 * turb))
            mix = np.power(np.clip(vein, 0.0, 1.0), 0.45)
        else:
            mix = np.clip(0.5 + 0.55 * turb, 0.0, 1.0)
        speck = rng.normal(0.0, 4.2, size=(H, W, 1)).astype(np.float32)
        tex = c_lo[None, None, :] + mix[..., None] * (c_hi - c_lo)[None, None, :] + speck
        return np.clip(tex, 20.0, 242.0).astype(np.float32), "stone", True

    if material_family == "fabric":
        palettes = [
            ([216, 206, 188], [186, 174, 154]),
            ([144, 168, 150], [114, 138, 120]),
            ([126, 146, 172], [96, 116, 142]),
            ([188, 138, 118], [156, 108, 90]),
            ([176, 172, 168], [142, 138, 134]),
            ([204, 192, 158], [174, 160, 126]),
        ]
        c_hi, c_lo = palettes[int(rng.integers(0, len(palettes)))]
        c_hi = np.array(c_hi, dtype=np.float32) * rng.uniform(0.90, 1.08, size=3).astype(np.float32)
        c_lo = np.array(c_lo, dtype=np.float32) * rng.uniform(0.90, 1.08, size=3).astype(np.float32)
        freq = float(rng.uniform(220.0, 420.0))
        weave = 0.5 + 0.25 * np.sin(freq * u) + 0.25 * np.sin(freq * v)
        macro = 0.5 + 0.5 * _fast_fbm_2d(u * 0.8, v * 0.8, rng, n_oct=2)
        mix = 0.65 * weave + 0.35 * macro
        tex = c_lo[None, None, :] + np.clip(mix, 0.0, 1.0)[..., None] * (c_hi - c_lo)[None, None, :]
        return np.clip(tex, 20.0, 242.0).astype(np.float32), "fabric", False

    if material_family == "solid":
        solid_palettes = [
            [222, 220, 214],
            [198, 186, 166],
            [168, 174, 180],
            [136, 164, 144],
            [124, 144, 168],
            [178, 144, 128],
            [96, 102, 108],
            [156, 158, 134],
            [208, 198, 206],
        ]
        base = np.array(solid_palettes[int(rng.integers(0, len(solid_palettes)))], dtype=np.float32)
        base *= rng.uniform(0.90, 1.10, size=3).astype(np.float32)
        grad_x = float(rng.uniform(-12.0, 12.0))
        grad_y = float(rng.uniform(-12.0, 12.0))
        grain = rng.normal(0.0, 2.2, size=(H, W, 1)).astype(np.float32)
        tex = base[None, None, :] + (grad_x * wx_grid + grad_y * wy_grid)[..., None] + grain
        return np.clip(tex, 22.0, 242.0).astype(np.float32), "solid", True

    if material_family == "vivid_solid":
        vivid_palettes = [
            ([118, 214, 78], [82, 178, 52]),
            ([54, 148, 62], [32, 104, 42]),
            ([196, 224, 62], [164, 194, 42]),
            ([70, 214, 198], [46, 174, 164]),
            ([76, 168, 236], [48, 132, 206]),
            ([212, 74, 178], [166, 44, 138]),
            ([238, 216, 68], [208, 184, 44]),
            ([236, 126, 48], [196, 86, 32]),
            ([214, 78, 48], [168, 52, 32]),
            ([234, 126, 158], [198, 92, 126]),
        ]
        c_hi, c_lo = vivid_palettes[int(rng.integers(0, len(vivid_palettes)))]
        c_hi = np.array(c_hi, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        c_lo = np.array(c_lo, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        turb = _fast_fbm_2d(u * 2.2, v * 2.2, rng, n_oct=3)
        fine_f = float(rng.uniform(160.0, 320.0))
        weave = 0.5 + 0.25 * np.sin(fine_f * u) + 0.25 * np.sin(fine_f * v)
        mix = np.clip(0.55 * (0.5 + 0.5 * turb) + 0.45 * weave, 0.0, 1.0)
        speck = rng.normal(0.0, 3.8, size=(H, W, 1)).astype(np.float32)
        tex = c_lo[None, None, :] + mix[..., None] * (c_hi - c_lo)[None, None, :] + speck
        return np.clip(tex, 24.0, 238.0).astype(np.float32), "vivid_solid", True

    if material_family == "vivid_check":
        check_palettes = [
            ([224, 58, 62], [236, 234, 230]),
            ([48, 128, 224], [234, 236, 240]),
            ([58, 186, 86], [234, 238, 230]),
            ([188, 68, 198], [238, 226, 240]),
            ([234, 146, 42], [238, 234, 214]),
            ([236, 206, 56], [62, 152, 220]),
            ([64, 68, 76], [224, 224, 220]),
        ]
        c_a, c_b = check_palettes[int(rng.integers(0, len(check_palettes)))]
        c_a = np.array(c_a, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        c_b = np.array(c_b, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        c_mid = 0.52 * c_a + 0.48 * c_b
        cell_m = float(rng.uniform(0.032, 0.088))
        su = (np.floor(u / cell_m).astype(np.int32) & 1).astype(np.float32)
        sv = (np.floor(v / cell_m).astype(np.int32) & 1).astype(np.float32)
        if float(rng.random()) < 0.65:
            lv = su + sv
            tex = np.where(
                lv[..., None] < 0.5,
                c_b[None, None, :],
                np.where(lv[..., None] < 1.5, c_mid[None, None, :], c_a[None, None, :]),
            )
        else:
            xor_m = (su != sv).astype(np.float32)
            tex = c_b[None, None, :] + xor_m[..., None] * (c_a - c_b)[None, None, :]
        wf = float(rng.uniform(220.0, 360.0))
        weave = 0.96 + 0.04 * (np.sin(wf * u) * np.cos(wf * v))
        tex = tex * weave[..., None]
        return np.clip(tex, 24.0, 238.0).astype(np.float32), "vivid_check", False

    if material_family == "vivid_stripe":
        stripe_palettes = [
            ([64, 184, 88], [234, 236, 228]),
            ([54, 134, 226], [234, 236, 240]),
            ([224, 68, 66], [238, 234, 228]),
            ([196, 76, 188], [238, 212, 236]),
            ([238, 198, 52], [234, 118, 46]),
            ([58, 198, 192], [228, 238, 238]),
        ]
        c_a, c_b = stripe_palettes[int(rng.integers(0, len(stripe_palettes)))]
        c_a = np.array(c_a, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        c_b = np.array(c_b, dtype=np.float32) * rng.uniform(0.92, 1.06, size=3).astype(np.float32)
        period = float(rng.uniform(0.036, 0.105))
        duty = float(rng.uniform(0.30, 0.65))
        frac = (u / period) - np.floor(u / period)
        m = (frac < duty).astype(np.float32)
        tex = c_b[None, None, :] + m[..., None] * (c_a - c_b)[None, None, :]
        return np.clip(tex, 24.0, 238.0).astype(np.float32), "vivid_stripe", False

    # vivid_pattern: multi-color geometric polka / diamond / wave motif
    pal = [
        ([236, 234, 224], [224, 68, 72], [58, 136, 224]),
        ([234, 226, 238], [186, 68, 192], [58, 184, 172]),
        ([238, 232, 204], [64, 174, 84], [232, 132, 48]),
        ([68, 134, 198], [236, 216, 72], [234, 236, 240]),
    ]
    c0, c1, c2 = pal[int(rng.integers(0, len(pal)))]
    c0 = np.array(c0, dtype=np.float32)
    c1 = np.array(c1, dtype=np.float32)
    c2 = np.array(c2, dtype=np.float32)
    cell = float(rng.uniform(0.055, 0.11))
    du = (u / cell) - np.floor(u / cell) - 0.5
    dv = (v / cell) - np.floor(v / cell) - 0.5
    rad = np.sqrt(du * du + dv * dv)
    m1 = (rad < 0.28).astype(np.float32)
    m2 = ((np.abs(du) + np.abs(dv)) > 0.58).astype(np.float32)
    tex = c0[None, None, :] * (1.0 - m1[..., None]) + c1[None, None, :] * m1[..., None]
    tex = tex * (1.0 - 0.65 * m2[..., None]) + c2[None, None, :] * (0.65 * m2[..., None])
    return np.clip(tex, 24.0, 238.0).astype(np.float32), "vivid_pattern", False


def sample_lut_bilinear(lut: np.ndarray, wx: np.ndarray, wy: np.ndarray) -> np.ndarray:
    """Vectorized bilinear lookup of `[LUT_H, LUT_W, 3]` world LUT at arbitrary `(wx, wy)`."""
    fx = (wx - LUT_X_MIN) * ((LUT_W - 1.0) / (LUT_X_MAX - LUT_X_MIN))
    fy = (wy - LUT_Y_MIN) * ((LUT_H - 1.0) / (LUT_Y_MAX - LUT_Y_MIN))
    fx = np.clip(fx, 0.0, LUT_W - 1.0001)
    fy = np.clip(fy, 0.0, LUT_H - 1.0001)
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    dx = (fx - x0)[..., None].astype(np.float32)
    dy = (fy - y0)[..., None].astype(np.float32)
    c00 = lut[y0, x0]
    c01 = lut[y0, x1]
    c10 = lut[y1, x0]
    c11 = lut[y1, x1]
    return (c00 * (1.0 - dx) + c01 * dx) * (1.0 - dy) + (c10 * (1.0 - dx) + c11 * dx) * dy


def generate_procedural_wall_sub(rng: np.random.Generator) -> np.ndarray:
    """Generate `[SUB_H, SUB_W, 3]` float32 room backdrop."""
    if float(rng.random()) < 0.55:
        wall_palettes = [
            [216, 212, 204],
            [182, 188, 196],
            [194, 202, 192],
            [164, 158, 150],
            [218, 204, 194],
            [106, 112, 120],
            [228, 228, 228],
            [172, 178, 162],
        ]
    else:
        wall_palettes = [
            [216, 178, 224],
            [166, 208, 228],
            [176, 216, 172],
            [232, 214, 148],
            [228, 168, 142],
            [148, 198, 198],
            [214, 158, 178],
            [116, 144, 186],
        ]
    c = np.array(wall_palettes[int(rng.integers(0, len(wall_palettes)))], dtype=np.float32)
    c *= rng.uniform(0.90, 1.08, size=3).astype(np.float32)
    yy = np.linspace(-0.5, 0.5, SUB_H, dtype=np.float32)[:, None]
    xx = np.linspace(-0.5, 0.5, SUB_W, dtype=np.float32)[None, :]
    gx = float(rng.uniform(-22.0, 22.0))
    gy = float(rng.uniform(-28.0, 28.0))
    plaster = rng.normal(0.0, 2.0, size=(SUB_H, SUB_W, 1)).astype(np.float32)
    wall = c[None, None, :] + (gx * xx + gy * yy)[..., None] + plaster
    return np.clip(wall, 24.0, 245.0).astype(np.float32)


def compute_color_bounce_tint(
    table_mean_rgb: np.ndarray,
    bounce_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute luminance-normalized, hue-bounded (`<= 2.5 deg`) ambient bounce gains `(fg_tint, shadow_tint)`."""
    t = np.maximum(np.asarray(table_mean_rgb, dtype=np.float32), 16.0)
    lum = max(float(np.dot(t, _LUM_W)), 16.0)
    chroma_dir = np.clip((t / lum) - 1.0, -0.55, 0.55)

    raw_fg = 1.0 + float(bounce_strength) * 0.45 * chroma_dir
    raw_fg = raw_fg / max(float(np.dot(raw_fg, _LUM_W)), 1e-6)
    dev_fg = raw_fg - 1.0
    max_dev = float(np.max(np.abs(dev_fg)))
    if max_dev > MAX_FG_BOUNCE_CH_DEV:
        dev_fg = dev_fg * (MAX_FG_BOUNCE_CH_DEV / max_dev)
    fg_tint = (1.0 + dev_fg).astype(np.float32)
    fg_tint = fg_tint / max(float(np.dot(fg_tint, _LUM_W)), 1e-6)
    spread = float(np.max(fg_tint) - np.min(fg_tint))
    if spread > 2.0 * MAX_FG_BOUNCE_CH_DEV:
        fg_tint = 1.0 + (fg_tint - 1.0) * ((2.0 * MAX_FG_BOUNCE_CH_DEV) / spread)
        fg_tint = (fg_tint / max(float(np.dot(fg_tint, _LUM_W)), 1e-6)).astype(np.float32)

    raw_sh = 1.0 + float(bounce_strength) * 1.75 * chroma_dir
    raw_sh = raw_sh / max(float(np.dot(raw_sh, _LUM_W)), 1e-6)
    dev_sh = np.clip(raw_sh - 1.0, -0.11, 0.11)
    shadow_tint = (1.0 + dev_sh).astype(np.float32)
    shadow_tint = shadow_tint / max(float(np.dot(shadow_tint, _LUM_W)), 1e-6)
    return fg_tint, shadow_tint


# --------------------------------------------------------------------------- Multi-View World-Space 3D Clutter


@dataclass(frozen=True)
class ClutterObjectSpec:
    """World-space 3D distractor specification projected identically into head and wrist views."""

    shape: str
    xy_world: tuple[float, float]
    z_table: float
    rad: float
    height: float
    hx: float
    hy: float
    yaw: float
    base_rgb: tuple[float, float, float]


@dataclass(frozen=True)
class RenderedDistractorPatch:
    y0: int
    y1: int
    x0: int
    x1: int
    rgb: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray
    shadow_mult: np.ndarray


@dataclass(frozen=True)
class CompositeClutterLayer:
    y0: int
    y1: int
    x0: int
    x1: int
    rgb: np.ndarray
    alpha: np.ndarray
    depth: np.ndarray
    shadow_mult: np.ndarray


def sample_clutter_object_spec(
    xy_world: tuple[float, float],
    z_table: float,
    rng: np.random.Generator,
    *,
    shape: str | None = None,
) -> ClutterObjectSpec:
    shapes = ("box", "cylinder", "cup", "disc_plate")
    chosen = shape if shape in shapes else str(rng.choice(shapes))
    rad = float(rng.uniform(0.018, 0.042))
    hx = float(rng.uniform(0.018, 0.042))
    hy = float(rng.uniform(0.018, 0.042))
    height = float(rng.uniform(0.014, 0.065)) if chosen != "disc_plate" else float(rng.uniform(0.008, 0.018))
    yaw = float(rng.uniform(0.0, 2.0 * math.pi))
    palette = [
        (214, 72, 62),
        (62, 134, 214),
        (72, 178, 92),
        (228, 186, 56),
        (178, 86, 188),
        (216, 132, 62),
        (196, 198, 204),
        (86, 92, 102),
    ]
    base = np.array(palette[int(rng.integers(0, len(palette)))], dtype=np.float32) * rng.uniform(0.86, 1.12, size=3)
    base = np.clip(base, 24.0, 240.0)
    return ClutterObjectSpec(
        shape=chosen,
        xy_world=(float(xy_world[0]), float(xy_world[1])),
        z_table=float(z_table),
        rad=rad,
        height=height,
        hx=hx,
        hy=hy,
        yaw=yaw,
        base_rgb=(float(base[0]), float(base[1]), float(base[2])),
    )


def render_clutter_object_for_camera(
    spec: ClutterObjectSpec,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    E_cam: np.ndarray,
    out_h: int,
    out_w: int,
    *,
    light_dir: np.ndarray,
    ambient_tint: np.ndarray,
    shadow_strength_scale: float = 1.0,
    T_cw: np.ndarray | None = None,
    t_min: float = 0.04,
) -> RenderedDistractorPatch | None:
    """Analytic ray-cast renderer for one 3D tabletop distractor in a pinhole camera."""
    if T_cw is None:
        T_cw = np.linalg.inv(E_cam)
    cx_w, cy_w = spec.xy_world
    cz_w = spec.z_table + 0.5 * spec.height
    center_w = np.array([cx_w, cy_w, cz_w], dtype=np.float64)
    center_gl = T_cw[:3, :3] @ center_w + T_cw[:3, 3]
    z_c = float(-center_gl[2])
    r_bound = max(spec.rad, math.hypot(spec.hx, spec.hy), 0.5 * spec.height) * 1.45
    if z_c <= max(t_min, 0.02) + 0.01 or z_c > 2.6:
        return None

    u_c = fx * float(center_gl[0]) / z_c + cx
    v_c = fy * float(-center_gl[1]) / z_c + cy
    px_r = max(3.0, min(float(out_w) * 0.45, (r_bound * 1.35) * fx / max(z_c - r_bound, 0.03)))
    x0 = max(0, int(math.floor(u_c - px_r)))
    x1 = min(out_w, int(math.ceil(u_c + px_r)) + 1)
    y0 = max(0, int(math.floor(v_c - px_r)))
    y1 = min(out_h, int(math.ceil(v_c + px_r)) + 1)
    if x1 <= x0 or y1 <= y0:
        return None

    ph, pw = y1 - y0, x1 - x0
    xs = np.arange(x0, x1, dtype=np.float32) + 0.5
    ys = np.arange(y0, y1, dtype=np.float32) + 0.5
    uu, vv = np.meshgrid(xs, ys)
    dirs_gl = np.stack([(uu - cx) / fx, -(vv - cy) / fy, -np.ones_like(uu)], axis=-1).astype(np.float32)
    R_wc = E_cam[:3, :3].astype(np.float32)
    ro = E_cam[:3, 3].astype(np.float32)
    rd = dirs_gl @ R_wc.T
    rd_norm = np.maximum(np.linalg.norm(rd, axis=-1, keepdims=True), 1e-6)
    rd_u = rd / rd_norm

    # Ray-cylinder/box intersection in local tabletop frame
    c_yaw, s_yaw = math.cos(-spec.yaw), math.sin(-spec.yaw)
    ox = ro[0] - cx_w
    oy = ro[1] - cy_w
    oz = ro[2] - spec.z_table
    rox = c_yaw * ox - s_yaw * oy
    roy = s_yaw * ox + c_yaw * oy
    rdx = c_yaw * rd_u[..., 0] - s_yaw * rd_u[..., 1]
    rdy = s_yaw * rd_u[..., 0] + c_yaw * rd_u[..., 1]
    rdz = rd_u[..., 2]

    if spec.shape == "box":
        hx, hy, hz = spec.hx, spec.hy, spec.height
        inv_x = np.where(np.abs(rdx) > 1e-6, 1.0 / np.where(np.abs(rdx) > 1e-6, rdx, 1.0), 1e9)
        inv_y = np.where(np.abs(rdy) > 1e-6, 1.0 / np.where(np.abs(rdy) > 1e-6, rdy, 1.0), 1e9)
        inv_z = np.where(np.abs(rdz) > 1e-6, 1.0 / np.where(np.abs(rdz) > 1e-6, rdz, 1.0), 1e9)
        tx1, tx2 = (-hx - rox) * inv_x, (hx - rox) * inv_x
        ty1, ty2 = (-hy - roy) * inv_y, (hy - roy) * inv_y
        tz1, tz2 = (0.0 - oz) * inv_z, (hz - oz) * inv_z
        tmin = np.maximum(np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2)), np.minimum(tz1, tz2))
        tmax = np.minimum(np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2)), np.maximum(tz1, tz2))
        hit = (tmax >= np.maximum(tmin, t_min)) & (tmin > t_min)
        t_hit = np.where(hit, tmin, np.inf).astype(np.float32)
        t_safe = np.where(hit, tmin, 0.0).astype(np.float32)
        px_l = rox + t_safe * rdx
        py_l = roy + t_safe * rdy
        pz_l = oz + t_safe * rdz
        n_l = np.zeros((ph, pw, 3), dtype=np.float32)
        top = np.abs(pz_l - hz) <= 1.5e-3
        sx = (~top) & (np.abs(np.abs(px_l) - hx) <= np.abs(np.abs(py_l) - hy))
        n_l[..., 2] = np.where(top, 1.0, 0.0)
        n_l[..., 0] = np.where(sx, np.sign(px_l), 0.0)
        n_l[..., 1] = np.where((~top) & (~sx), np.sign(py_l), 0.0)
    else:
        r = spec.rad
        hz = spec.height
        a = rdx * rdx + rdy * rdy
        b = 2.0 * (rox * rdx + roy * rdy)
        c = rox * rox + roy * roy - r * r
        disc = b * b - 4.0 * a * c
        valid_c = (disc >= 0.0) & (a > 1e-8)
        sq = np.sqrt(np.maximum(disc, 0.0))
        t_side = np.where(valid_c, (-b - sq) / np.maximum(2.0 * a, 1e-8), np.inf)
        z_side = oz + t_side * rdz
        hit_side = valid_c & (t_side > t_min) & (z_side >= 0.0) & (z_side <= hz)
        t_side = np.where(hit_side, t_side, np.inf)

        t_top = np.where(rdz < -1e-6, (hz - oz) / np.where(rdz < -1e-6, rdz, -1.0), np.inf)
        x_top = rox + t_top * rdx
        y_top = roy + t_top * rdy
        hit_top = (t_top > t_min) & ((x_top * x_top + y_top * y_top) <= r * r)
        t_top = np.where(hit_top, t_top, np.inf)

        use_top = t_top < t_side
        t_hit = np.minimum(t_top, t_side).astype(np.float32)
        hit = np.isfinite(t_hit)
        t_safe = np.where(hit, t_hit, 0.0).astype(np.float32)
        px_l = rox + t_safe * rdx
        py_l = roy + t_safe * rdy
        n_len = np.maximum(np.hypot(px_l, py_l), 1e-5)
        n_l = np.zeros((ph, pw, 3), dtype=np.float32)
        n_l[..., 0] = np.where(use_top, 0.0, px_l / n_len)
        n_l[..., 1] = np.where(use_top, 0.0, py_l / n_len)
        n_l[..., 2] = np.where(use_top, 1.0, 0.0)

    if not hit.any():
        return None

    # Rotate local normal back to world frame & shade
    cw, sw = math.cos(spec.yaw), math.sin(spec.yaw)
    nx_w = cw * n_l[..., 0] - sw * n_l[..., 1]
    ny_w = sw * n_l[..., 0] + cw * n_l[..., 1]
    nz_w = n_l[..., 2]
    ndotl = np.clip(nx_w * light_dir[0] + ny_w * light_dir[1] + nz_w * light_dir[2], 0.0, 1.0)
    shade = (0.36 + 0.64 * ndotl)[..., None]
    base_rgb = np.array(spec.base_rgb, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip(base_rgb * shade * ambient_tint.reshape(1, 1, 3), 0.0, 255.0).astype(np.float32)

    # Soft contact shadow on tabletop plane `z = spec.z_table`
    valid_ray = rd[..., 2] < -1e-4
    t_pl = np.where(valid_ray, (spec.z_table - ro[2]) / np.where(valid_ray, rd[..., 2], -1.0), -1.0)
    sx_w = ro[0] + t_pl * rd[..., 0] - cx_w + 0.35 * spec.height * (light_dir[0] / max(light_dir[2], 0.3))
    sy_w = ro[1] + t_pl * rd[..., 1] - cy_w + 0.35 * spec.height * (light_dir[1] / max(light_dir[2], 0.3))
    s_dist = np.hypot(sx_w, sy_w) / max(spec.rad * 1.45, 0.02)
    shad_drop = 0.28 * float(np.clip(shadow_strength_scale, 0.7, 1.3))
    shadow_mult = np.where((t_pl > 0.02) & (~hit), 1.0 - shad_drop * np.exp(-1.8 * s_dist * s_dist), 1.0).astype(
        np.float32
    )

    depth_gl = np.where(hit, t_hit / rd_norm[..., 0], np.inf).astype(np.float32)
    alpha = hit.astype(np.float32)
    return RenderedDistractorPatch(
        y0=y0,
        y1=y1,
        x0=x0,
        x1=x1,
        rgb=rgb,
        alpha=alpha,
        depth=depth_gl,
        shadow_mult=shadow_mult,
    )


def composite_clutter_patches(patches: Sequence[RenderedDistractorPatch]) -> CompositeClutterLayer | None:
    if not patches:
        return None
    y0 = min(p.y0 for p in patches)
    y1 = max(p.y1 for p in patches)
    x0 = min(p.x0 for p in patches)
    x1 = max(p.x1 for p in patches)
    H, W = y1 - y0, x1 - x0
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    alpha = np.zeros((H, W), dtype=np.float32)
    depth = np.full((H, W), np.inf, dtype=np.float32)
    shad = np.ones((H, W), dtype=np.float32)
    for p in patches:
        ly0, ly1 = p.y0 - y0, p.y1 - y0
        lx0, lx1 = p.x0 - x0, p.x1 - x0
        shad[ly0:ly1, lx0:lx1] = np.minimum(shad[ly0:ly1, lx0:lx1], p.shadow_mult)
        closer = (p.alpha > 0.01) & (p.depth < depth[ly0:ly1, lx0:lx1])
        if closer.any():
            sub_d = depth[ly0:ly1, lx0:lx1]
            sub_a = alpha[ly0:ly1, lx0:lx1]
            sub_r = rgb[ly0:ly1, lx0:lx1]
            sub_d[closer] = p.depth[closer]
            sub_a[closer] = p.alpha[closer]
            sub_r[closer] = p.rgb[closer]
    return CompositeClutterLayer(y0=y0, y1=y1, x0=x0, x1=x1, rgb=rgb, alpha=alpha, depth=depth, shadow_mult=shad)


# --------------------------------------------------------------------------- Main Tri-Camera Visual Augmenter


@dataclass(frozen=True)
class Clip3CamAugParams:
    """Clip-consistent tri-camera visual augmentation parameters."""

    task: str
    material_family: str
    world_table_lut: np.ndarray
    head_table_tex_sub: np.ndarray
    wall_tex_sub: np.ndarray
    replace_wall: bool
    light_dir: np.ndarray
    fg_bounce_tint: np.ndarray
    shadow_bounce_tint: np.ndarray
    shadow_gamma: float
    shadow_floor: float
    spec_sheen_amp: float
    spec_center_xy: tuple[float, float]
    clutter_specs: tuple[ClutterObjectSpec, ...]
    head_clutter: CompositeClutterLayer | None
    wrist_wood_gain_fallback: tuple[float, float, float]

    @property
    def n_distractors(self) -> int:
        return len(self.clutter_specs)


class TriCameraVisualAugmenter:
    """Geometrically-consistent 3-camera tabletop, lighting, and 3D clutter augmenter.

    Supports either precomputed per-task background bundles (`tables_dir`) or pure analytic
    zero-asset ray-plane geometry (`tables_dir=None`). Completely task-agnostic; optional
    task exclusion is passed explicitly via `exclude_tasks`.
    """

    def __init__(
        self,
        tables_dir: str | Path | None = None,
        *,
        geometry: RobotCameraGeometry | None = None,
        exclude_tasks: Sequence[str] | set[str] | None = None,
        min_distractors: int = 4,
        max_distractors: int = 10,
        min_ee_clearance_m: float = 0.105,
    ) -> None:
        self.geometry = geometry if geometry is not None else RobotCameraGeometry()
        self.exclude_tasks: frozenset[str] = frozenset(str(t) for t in (exclude_tasks or ()))
        self.tables_dir: Path | None = Path(tables_dir).resolve() if tables_dir is not None else None
        self.manifest: dict[str, Any] | None = None
        self.supported_tasks: frozenset[str] | None = None
        self._bundles: dict[str, dict[str, Any]] = {}

        if self.tables_dir is not None:
            manifest_p = self.tables_dir / "manifest.json"
            geom_p = self.tables_dir / "global_geometry_head960x736.npz"
            if not manifest_p.is_file() or not geom_p.is_file():
                raise FileNotFoundError(f"Missing tabletop tables in {self.tables_dir}")
            self.manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            geom = np.load(geom_p)
            self.K_head = np.asarray(geom["K_head"], dtype=np.float64)
            self.E_head = np.asarray(geom["E_head"], dtype=np.float64)
            self.T_left_base = np.asarray(geom["T_world_left_base"], dtype=np.float64)
            self.T_right_base = np.asarray(geom["T_world_right_base"], dtype=np.float64)
            self.z_table = float(geom["z_table"])
            self.wx_sub = np.asarray(geom["world_x"][::2, ::2], dtype=np.float32).copy()
            self.wy_sub = np.asarray(geom["world_y"][::2, ::2], dtype=np.float32).copy()
            self.supported_tasks = frozenset(self.manifest["tasks"]) - self.exclude_tasks
        else:
            self.K_head = self.geometry.K_head.copy()
            self.E_head = self.geometry.E_head.copy()
            self.T_left_base = self.geometry.T_left_base.copy()
            self.T_right_base = self.geometry.T_right_base.copy()
            self.z_table = float(self.geometry.z_table)
            self.wx_sub, self.wy_sub = self._compute_analytic_head_plane_grid()

        self.T_cw_head = np.linalg.inv(self.E_head)
        lut_xs = np.linspace(LUT_X_MIN, LUT_X_MAX, LUT_W, dtype=np.float32)
        lut_ys = np.linspace(LUT_Y_MIN, LUT_Y_MAX, LUT_H, dtype=np.float32)
        self.lut_wx, self.lut_wy = np.meshgrid(lut_xs, lut_ys)

        self.head_sub_fx = float(self.K_head[0, 0]) * (float(SUB_W) / 640.0)
        self.head_sub_fy = float(self.K_head[1, 1]) * (float(SUB_H) / 480.0)
        self.head_sub_cx = float(self.K_head[0, 2]) * (float(SUB_W) / 640.0)
        self.head_sub_cy = float(self.K_head[1, 2]) * (float(SUB_H) / 480.0)

        self.head_rob_fx = float(self.K_head[0, 0]) * (float(ROB_W) / 640.0)
        self.head_rob_fy = float(self.K_head[1, 1]) * (float(ROB_H) / 480.0)
        self.head_rob_cx = float(self.K_head[0, 2]) * (float(ROB_W) / 640.0)
        self.head_rob_cy = float(self.K_head[1, 2]) * (float(ROB_H) / 480.0)

        u_wr, v_wr = np.meshgrid(np.arange(WR_W, dtype=np.float32) + 0.5, np.arange(WR_H, dtype=np.float32) + 0.5)
        self.wr_dirs_gl = np.stack(
            [(u_wr - WR_CX) / WR_FX, -(v_wr - WR_CY) / WR_FY, -np.ones_like(u_wr)],
            axis=-1,
        ).astype(np.float32)

        self.min_distractors = int(min_distractors)
        self.max_distractors = int(max_distractors)
        self.min_ee_clearance_m = float(min_ee_clearance_m)
        self._analytic_bundle = self._build_analytic_default_bundle()

    def _compute_analytic_head_plane_grid(self) -> tuple[np.ndarray, np.ndarray]:
        fx = float(self.K_head[0, 0]) * (float(SUB_W) / 640.0)
        fy = float(self.K_head[1, 1]) * (float(SUB_H) / 480.0)
        cx = float(self.K_head[0, 2]) * (float(SUB_W) / 640.0)
        cy = float(self.K_head[1, 2]) * (float(SUB_H) / 480.0)
        u, v = np.meshgrid(np.arange(SUB_W, dtype=np.float32) + 0.5, np.arange(SUB_H, dtype=np.float32) + 0.5)
        dirs_gl = np.stack([(u - cx) / fx, -(v - cy) / fy, -np.ones_like(u)], axis=-1)
        rd = dirs_gl @ self.E_head[:3, :3].astype(np.float32).T
        ro = self.E_head[:3, 3].astype(np.float32)
        valid = rd[..., 2] < -1e-4
        t = np.where(valid, (self.z_table - ro[2]) / np.where(valid, rd[..., 2], -1.0), 0.0)
        wx = (ro[0] + t * rd[..., 0]).astype(np.float32)
        wy = (ro[1] + t * rd[..., 1]).astype(np.float32)
        return wx, wy

    def _build_analytic_default_bundle(self) -> dict[str, Any]:
        in_slab = (
            (np.abs(self.wx_sub) <= TABLE_SLAB_X_ABS)
            & (self.wy_sub >= TABLE_SLAB_Y_MIN)
            & (self.wy_sub <= TABLE_SLAB_Y_MAX)
        )
        wall_mask = np.zeros((SUB_H, SUB_W), dtype=bool)
        wall_mask[: int(SUB_H * 0.24), :] = ~in_slab[: int(SUB_H * 0.24), :]
        med = np.array(self.geometry.default_table_rgb_med, dtype=np.float32)
        bg = np.broadcast_to(med.reshape(1, 1, 3), (SUB_H, SUB_W, 3)).copy()
        ring = self._build_peripheral_ring_sites(in_slab, np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32))
        return {
            "bg_head_sub": bg,
            "inv_bg_sub": (1.0 / np.maximum(bg, 16.0)).astype(np.float32),
            "table_mask_sub": in_slab,
            "wall_mask_sub": wall_mask,
            "periph_ring": ring,
            "table_rgb_med": med,
            "analytic": True,
        }

    def _build_peripheral_ring_sites(
        self,
        table_mask_sub: np.ndarray,
        orig_safe_xy: np.ndarray,
        ee_xy_unique: np.ndarray,
    ) -> dict[str, np.ndarray]:
        grid_mask = table_mask_sub[::4, ::4]
        wxs = self.wx_sub[::4, ::4][grid_mask]
        wys = self.wy_sub[::4, ::4][grid_mask]
        keep = (
            (np.abs(wxs) <= 0.54)
            & (wys >= -0.25)
            & (wys <= 0.285)
            & ((wys >= 0.06) | (np.abs(wxs) >= 0.37))
        )
        cand = np.stack([wxs[keep], wys[keep]], axis=-1).astype(np.float32)

        if len(cand) > 0 and len(ee_xy_unique) > 0:
            ee = np.asarray(ee_xy_unique, dtype=np.float32)
            dmin = np.full(len(cand), 999.0, dtype=np.float32)
            for i in range(0, len(cand), 512):
                d = np.linalg.norm(cand[i : i + 512, None, :] - ee[None, :, :], axis=-1).min(axis=1)
                dmin[i : i + 512] = d
            cand = cand[dmin >= self.min_ee_clearance_m]

        if len(orig_safe_xy) > 0:
            orig_periph = orig_safe_xy[(orig_safe_xy[:, 1] >= 0.04) | (np.abs(orig_safe_xy[:, 0]) >= 0.36)]
            all_sites = (
                np.concatenate([orig_periph.astype(np.float32), cand], axis=0)
                if len(cand) > 0
                else orig_periph.astype(np.float32)
            )
        else:
            all_sites = cand

        if len(all_sites) > 0:
            q = np.round(all_sites / 0.025).astype(np.int32)
            _, uniq_idx = np.unique(q, axis=0, return_index=True)
            all_sites = all_sites[np.sort(uniq_idx)]

        top_sites = all_sites[all_sites[:, 1] >= 0.08] if len(all_sites) else all_sites
        left_sites = all_sites[(all_sites[:, 0] <= -0.37) & (all_sites[:, 1] < 0.08)] if len(all_sites) else all_sites
        right_sites = all_sites[(all_sites[:, 0] >= 0.37) & (all_sites[:, 1] < 0.08)] if len(all_sites) else all_sites
        return {"all": all_sites, "top": top_sites, "left": left_sites, "right": right_sites}

    def get_task_bundle(self, task: str) -> dict[str, Any] | None:
        if task in self.exclude_tasks:
            return None
        if self.tables_dir is None:
            return self._analytic_bundle
        if self.supported_tasks is not None and task not in self.supported_tasks:
            return self._analytic_bundle
        b = self._bundles.get(task)
        if b is None:
            npz = np.load(self.tables_dir / f"{task}_bundle.npz")
            bg960 = np.asarray(npz["bg_head_960"], dtype=np.float32)
            bg_sub = np.ascontiguousarray(bg960[::2, ::2])
            tbl960 = np.asarray(npz["table_mask_960"], dtype=bool)
            tbl_sub = np.ascontiguousarray(tbl960[::2, ::2])
            wall960 = np.asarray(npz["wall_mask_960"], dtype=bool)
            orig_safe = np.asarray(npz["safe_distractor_xy"], dtype=np.float32)
            ee_xy = np.asarray(npz["ee_xy_unique"], dtype=np.float32)
            ring = self._build_peripheral_ring_sites(tbl_sub, orig_safe, ee_xy)
            b = {
                "bg_head_sub": bg_sub,
                "inv_bg_sub": (1.0 / np.maximum(bg_sub, 16.0)).astype(np.float32),
                "table_mask_sub": tbl_sub,
                "wall_mask_sub": np.ascontiguousarray(wall960[::2, ::2]),
                "periph_ring": ring,
                "table_rgb_med": np.asarray(npz["table_rgb_med"], dtype=np.float32),
                "analytic": False,
            }
            self._bundles[task] = b
        return b

    def _sample_clutter_specs_and_head(
        self,
        bundle: dict[str, Any],
        rng: np.random.Generator,
        *,
        n_target: int,
        light_dir: np.ndarray,
        ambient_tint: np.ndarray,
        shadow_strength_scale: float,
    ) -> tuple[tuple[ClutterObjectSpec, ...], CompositeClutterLayer | None]:
        ring = bundle["periph_ring"]
        if len(ring["all"]) == 0 or n_target <= 0:
            return (), None

        specs: list[ClutterObjectSpec] = []
        patches: list[RenderedDistractorPatch] = []
        chosen: list[tuple[np.ndarray, float]] = []
        pts = ring["all"]
        for idx in rng.permutation(len(pts)):
            if len(specs) >= n_target:
                break
            pt = pts[int(idx)]
            if any(float(np.linalg.norm(pt - c_xy)) < (c_rad + 0.044) for c_xy, c_rad in chosen):
                continue
            spec = sample_clutter_object_spec((float(pt[0]), float(pt[1])), self.z_table, rng)
            patch = render_clutter_object_for_camera(
                spec,
                self.head_sub_fx,
                self.head_sub_fy,
                self.head_sub_cx,
                self.head_sub_cy,
                self.E_head,
                SUB_H,
                SUB_W,
                light_dir=light_dir,
                ambient_tint=ambient_tint,
                shadow_strength_scale=shadow_strength_scale,
                T_cw=self.T_cw_head,
                t_min=0.05,
            )
            if patch is None:
                continue
            specs.append(spec)
            patches.append(patch)
            chosen.append((pt, spec.rad))
        return tuple(specs), composite_clutter_patches(patches)

    def sample_clip_params(
        self,
        task: str = "default",
        rng: np.random.Generator | None = None,
        *,
        p: float = 0.48,
        wall_prob: float = 0.85,
        distractor_prob: float = 0.85,
        min_distractors: int | None = None,
        max_distractors: int | None = None,
        material_family: str | None = None,
    ) -> Clip3CamAugParams | None:
        if task in self.exclude_tasks or p <= 0.0:
            return None
        if rng is None:
            rng = np.random.default_rng()
        if p < 1.0 and float(rng.random()) >= float(p):
            return None

        bundle = self.get_task_bundle(task)
        if bundle is None:
            return None

        world_lut, fam, is_glossy = generate_world_tabletop_lut(
            self.lut_wx, self.lut_wy, rng, material_family=material_family
        )

        az = float(rng.uniform(0.0, 2.0 * math.pi))
        el = float(rng.uniform(math.radians(46.0), math.radians(76.0)))
        light_dir = np.array(
            [math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)],
            dtype=np.float32,
        )
        light_dir /= max(float(np.linalg.norm(light_dir)), 1e-6)

        spec_sheen_amp = float(rng.uniform(0.03, 0.13)) if (is_glossy and float(rng.random()) < 0.70) else 0.0
        spec_center_xy = (float(rng.uniform(-0.35, 0.35)), float(rng.uniform(-0.18, 0.24)))
        if spec_sheen_amp > 0.0:
            dx_s = self.lut_wx - spec_center_xy[0]
            dy_s = self.lut_wy - spec_center_xy[1]
            sheen = (spec_sheen_amp * 255.0) * np.exp(-(dx_s * dx_s + dy_s * dy_s) / (2.0 * 0.26 * 0.26))
            world_lut = np.clip(world_lut + sheen[..., None], 0.0, 255.0).astype(np.float32)

        head_tex_sub = sample_lut_bilinear(world_lut, self.wx_sub, self.wy_sub)
        t_new_mean = head_tex_sub[bundle["table_mask_sub"]].mean(axis=0)
        t_old_mean = np.maximum(bundle["table_rgb_med"], 16.0)
        w_gain = np.clip(t_new_mean / t_old_mean, 0.48, 1.95)

        bounce_strength = float(rng.uniform(0.04, 0.14))
        fg_bounce_tint, shadow_bounce_tint = compute_color_bounce_tint(t_new_mean, bounce_strength)
        shadow_gamma = float(rng.uniform(0.80, 1.32))
        shadow_floor = float(rng.uniform(0.18, 0.32))

        replace_wall = float(rng.random()) < float(wall_prob)
        wall_sub = generate_procedural_wall_sub(rng) if replace_wall else bundle["bg_head_sub"]

        specs: tuple[ClutterObjectSpec, ...] = ()
        head_clutter: CompositeClutterLayer | None = None
        if float(rng.random()) < float(distractor_prob):
            lo_d = self.min_distractors if min_distractors is None else int(min_distractors)
            hi_d = self.max_distractors if max_distractors is None else int(max_distractors)
            n_dist = int(rng.integers(lo_d, hi_d + 1)) if hi_d >= lo_d else lo_d
            specs, head_clutter = self._sample_clutter_specs_and_head(
                bundle,
                rng,
                n_target=n_dist,
                light_dir=light_dir,
                ambient_tint=fg_bounce_tint,
                shadow_strength_scale=shadow_gamma,
            )

        return Clip3CamAugParams(
            task=task,
            material_family=fam,
            world_table_lut=world_lut,
            head_table_tex_sub=head_tex_sub,
            wall_tex_sub=wall_sub,
            replace_wall=replace_wall,
            light_dir=light_dir,
            fg_bounce_tint=fg_bounce_tint,
            shadow_bounce_tint=shadow_bounce_tint,
            shadow_gamma=shadow_gamma,
            shadow_floor=shadow_floor,
            spec_sheen_amp=spec_sheen_amp,
            spec_center_xy=spec_center_xy,
            clutter_specs=specs,
            head_clutter=head_clutter,
            wrist_wood_gain_fallback=(float(w_gain[0]), float(w_gain[1]), float(w_gain[2])),
        )

    @staticmethod
    def _bare_wood_mask(rgb: np.ndarray) -> np.ndarray:
        """Warm wood tabletop chromaticity gate in `[0, 1]` protecting colored and foreground objects."""
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        inv_g = 1.0 / np.maximum(g, 8.0)
        inv_b = 1.0 / np.maximum(b, 8.0)
        rg = r * inv_g
        rb = r * inv_b
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        red_yellow_ratio = (r - g) / np.maximum(g - b, 3.0)
        return (
            np.clip((lum - 24.0) / 16.0, 0.0, 1.0)
            * np.clip((206.0 - lum) / 24.0, 0.0, 1.0)
            * np.clip((198.0 - r) / 20.0, 0.0, 1.0)
            * np.clip((rg - 1.14) / 0.12, 0.0, 1.0)
            * np.clip((2.65 - rg) / 0.35, 0.0, 1.0)
            * np.clip((rb - 1.24) / 0.14, 0.0, 1.0)
            * np.clip((4.85 - rb) / 0.65, 0.0, 1.0)
            * np.clip((g - b + 2.0) / 8.0, 0.0, 1.0)
            * np.clip((red_yellow_ratio - 1.38) / 0.42, 0.0, 1.0)
        ).astype(np.float32)

    def _augment_single_wrist_tile(
        self,
        tile_480x384: np.ndarray,
        params: Clip3CamAugParams,
        E_cam: np.ndarray,
        caps_for_cam: Sequence[tuple[np.ndarray, np.ndarray, float]],
        table_rgb_med: np.ndarray,
    ) -> np.ndarray:
        wr_sub = tile_480x384[1::4, 1::4].astype(np.float32)
        T_cw = np.linalg.inv(E_cam)

        rob_mask, rob_depth = rasterize_capsules_depth_cam(
            caps_for_cam, WR_FX, WR_FY, WR_CX, WR_CY, E_cam, WR_H, WR_W, z_min=0.025, T_cw=T_cw
        )
        w_wood = self._bare_wood_mask(wr_sub)

        R_wc = E_cam[:3, :3].astype(np.float32)
        ro = E_cam[:3, 3].astype(np.float32)
        rd = self.wr_dirs_gl @ R_wc.T
        dz = rd[..., 2]
        valid_ray = dz < -1e-4
        t_tbl = np.where(valid_ray, (self.z_table - ro[2]) / np.where(valid_ray, dz, -1.0), -1.0)
        hit_tbl = valid_ray & (t_tbl > 0.035) & (t_tbl < 2.2)

        wx = ro[0] + t_tbl * rd[..., 0]
        wy = ro[1] + t_tbl * rd[..., 1]
        in_slab = (
            hit_tbl
            & (np.abs(wx) <= TABLE_SLAB_X_ABS)
            & (wy >= TABLE_SLAB_Y_MIN)
            & (wy <= TABLE_SLAB_Y_MAX)
        )

        alpha_tbl = np.where(in_slab & (~rob_mask), w_wood, 0.0).astype(np.float32)
        comp = np.clip(wr_sub * params.fg_bounce_tint[None, None, :], 0.0, 255.0)

        active = alpha_tbl > 0.01
        if active.any():
            wx_a = wx[active]
            wy_a = wy[active]
            ix = np.clip(((wx_a - LUT_X_MIN) * ((LUT_W - 1.0) / (LUT_X_MAX - LUT_X_MIN))).astype(np.int32), 0, LUT_W - 1)
            iy = np.clip(((wy_a - LUT_Y_MIN) * ((LUT_H - 1.0) / (LUT_Y_MAX - LUT_Y_MIN))).astype(np.int32), 0, LUT_H - 1)
            tex_a = params.world_table_lut[iy, ix]

            inv_med = 1.0 / np.maximum(table_rgb_med, 16.0)
            wr_a = wr_sub[active]
            s_lum_a = (
                0.2126 * wr_a[:, 0] * inv_med[0]
                + 0.7152 * wr_a[:, 1] * inv_med[1]
                + 0.0722 * wr_a[:, 2] * inv_med[2]
            )
            s_lum_c = np.clip(s_lum_a, params.shadow_floor, 1.42)
            s_mod = np.power(s_lum_c, params.shadow_gamma)
            sh_w = np.clip((0.92 - s_lum_c) * 1.4, 0.0, 1.0)[:, None]
            sh_tint = 1.0 + sh_w * (params.shadow_bounce_tint[None, :] - 1.0)
            tbl_a = np.clip(tex_a * (s_mod[:, None] * sh_tint), 0.0, 255.0)
            a_col = alpha_tbl[active, None]
            comp[active] = comp[active] * (1.0 - a_col) + tbl_a * a_col

        if params.clutter_specs:
            wr_patches: list[RenderedDistractorPatch] = []
            for spec in params.clutter_specs:
                p = render_clutter_object_for_camera(
                    spec,
                    WR_FX,
                    WR_FY,
                    WR_CX,
                    WR_CY,
                    E_cam,
                    WR_H,
                    WR_W,
                    light_dir=params.light_dir,
                    ambient_tint=params.fg_bounce_tint,
                    shadow_strength_scale=params.shadow_gamma,
                    T_cw=T_cw,
                    t_min=0.025,
                )
                if p is not None:
                    wr_patches.append(p)
            cl = composite_clutter_patches(wr_patches)
            if cl is not None:
                sub_comp = comp[cl.y0 : cl.y1, cl.x0 : cl.x1]
                sub_rob_d = rob_depth[cl.y0 : cl.y1, cl.x0 : cl.x1]
                sub_a_tbl = alpha_tbl[cl.y0 : cl.y1, cl.x0 : cl.x1]
                shad_w = 1.0 - (1.0 - cl.shadow_mult) * sub_a_tbl
                sub_comp *= shad_w[..., None]
                in_front_of_robot = sub_rob_d > cl.depth
                bare_wood_safe = sub_a_tbl > 0.28
                eff_a = np.where(in_front_of_robot & bare_wood_safe, cl.alpha, 0.0).astype(np.float32)
                sub_comp[:] = sub_comp * (1.0 - eff_a[..., None]) + cl.rgb * eff_a[..., None]

        comp_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)
        return np.asarray(
            Image.fromarray(comp_u8).resize((WRIST_TILE_W, WRIST_TILE_H), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

    def apply_to_hero_top_mosaic(
        self,
        mosaic: np.ndarray,
        params: Clip3CamAugParams | None,
        *,
        state14: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply clip-consistent 3-camera augmentation to a `[1120, 960, 3]` RGB mosaic."""
        if params is None:
            return mosaic
        bundle = self.get_task_bundle(params.task)
        if bundle is None:
            return mosaic

        out = np.empty_like(mosaic)
        head_sub = mosaic[:HEAD_H:2, :HEAD_W:2].astype(np.float32)
        inv_bg = bundle["inv_bg_sub"]
        tbl_mask = bundle["table_mask_sub"]
        wall_mask = bundle["wall_mask_sub"]

        E_left = E_right = None
        caps_l: list[tuple[np.ndarray, np.ndarray, float]] = []
        caps_r: list[tuple[np.ndarray, np.ndarray, float]] = []
        self_fl: list[tuple[np.ndarray, np.ndarray, float]] = []
        self_fr: list[tuple[np.ndarray, np.ndarray, float]] = []
        if state14 is not None:
            E_left, E_right, caps_l, caps_r, self_fl, self_fr = arx5_wrist_camera_extrinsics(
                state14,
                self.T_left_base,
                self.T_right_base,
                T_link6_wrist_cam_left=self.geometry.T_link6_wrist_cam_left,
                T_link6_wrist_cam_right=self.geometry.T_link6_wrist_cam_right,
            )
            rob_m_q, rob_d_q = rasterize_capsules_depth_cam(
                caps_l + caps_r,
                self.head_rob_fx,
                self.head_rob_fy,
                self.head_rob_cx,
                self.head_rob_cy,
                self.E_head,
                ROB_H,
                ROB_W,
                z_min=0.08,
                T_cw=self.T_cw_head,
            )
            rob_mask_sub = rob_m_q.repeat(2, axis=0).repeat(2, axis=1)
            rob_depth_sub = rob_d_q.repeat(2, axis=0).repeat(2, axis=1)
        else:
            rob_mask_sub = np.zeros((SUB_H, SUB_W), dtype=bool)
            rob_depth_sub = np.full((SUB_H, SUB_W), np.inf, dtype=np.float32)

        ratio = head_sub * inv_bg
        s_lum = 0.2126 * ratio[..., 0] + 0.7152 * ratio[..., 1] + 0.0722 * ratio[..., 2]
        chroma_dev = np.maximum(
            np.abs(ratio[..., 0] - s_lum),
            np.maximum(np.abs(ratio[..., 1] - s_lum), np.abs(ratio[..., 2] - s_lum)),
        )

        if bundle.get("analytic", False):
            w_wood = self._bare_wood_mask(head_sub)
            alpha_tbl = np.where(tbl_mask & (~rob_mask_sub), w_wood, 0.0).astype(np.float32)
        else:
            c_thresh = np.where(rob_mask_sub, 0.09, 0.145)
            l_thresh = np.where(rob_mask_sub, 0.42, 0.26)
            c_score = np.clip((c_thresh - chroma_dev) * 14.0, 0.0, 1.0)
            l_lo = np.clip((s_lum - l_thresh) * 10.0, 0.0, 1.0)
            l_hi = np.clip((1.38 - s_lum) * 7.14, 0.0, 1.0)
            alpha_tbl = np.where(tbl_mask, c_score * l_lo * l_hi, 0.0).astype(np.float32)

        s_lum_c = np.clip(s_lum, params.shadow_floor, 1.42)
        s_mod = np.power(s_lum_c, params.shadow_gamma)
        sh_w = np.clip((0.92 - s_lum_c) * 1.4, 0.0, 1.0)
        sh_gain = s_mod[..., None] * (1.0 + sh_w[..., None] * (params.shadow_bounce_tint - 1.0)[None, None, :])
        tbl_new = np.clip(params.head_table_tex_sub * sh_gain, 0.0, 255.0)

        fg_head = np.clip(head_sub * params.fg_bounce_tint[None, None, :], 0.0, 255.0)
        a_t = alpha_tbl[..., None]
        comp = fg_head * (1.0 - a_t) + tbl_new * a_t

        if params.replace_wall and not bundle.get("analytic", False):
            w_c = np.clip((0.14 - chroma_dev) * 16.0, 0.0, 1.0)
            w_lo = np.clip((s_lum - 0.35) * 8.0, 0.0, 1.0)
            w_hi = np.clip((1.35 - s_lum) * 8.0, 0.0, 1.0)
            alpha_wall = np.where(wall_mask & (~rob_mask_sub), w_c * w_lo * w_hi, 0.0).astype(np.float32)
            a_w = alpha_wall[..., None]
            wall_new = np.clip(np.clip(s_lum, 0.40, 1.32)[..., None] * params.wall_tex_sub, 0.0, 255.0)
            comp = comp * (1.0 - a_w) + wall_new * a_w

        cl = params.head_clutter
        if cl is not None:
            sub_comp = comp[cl.y0 : cl.y1, cl.x0 : cl.x1]
            sub_rob_d = rob_depth_sub[cl.y0 : cl.y1, cl.x0 : cl.x1]
            sub_a_tbl = alpha_tbl[cl.y0 : cl.y1, cl.x0 : cl.x1]
            sub_tbl_m = tbl_mask[cl.y0 : cl.y1, cl.x0 : cl.x1]
            shad_w = 1.0 - (1.0 - cl.shadow_mult) * sub_a_tbl
            sub_comp *= shad_w[..., None]
            in_front_of_robot = sub_rob_d > cl.depth
            sub_fg_safe = (sub_a_tbl > 0.25) | (~sub_tbl_m)
            eff_a = np.where(in_front_of_robot & sub_fg_safe, cl.alpha, 0.0).astype(np.float32)
            sub_comp[:] = sub_comp * (1.0 - eff_a[..., None]) + cl.rgb * eff_a[..., None]

        comp_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)
        out[:HEAD_H, :HEAD_W] = comp_u8.repeat(2, axis=0).repeat(2, axis=1)

        if E_left is not None and E_right is not None:
            caps_for_left = self_fl + caps_r
            caps_for_right = caps_l + self_fr
            out[HEAD_H:, :WRIST_TILE_W] = self._augment_single_wrist_tile(
                mosaic[HEAD_H:, :WRIST_TILE_W], params, E_left, caps_for_left, bundle["table_rgb_med"]
            )
            out[HEAD_H:, WRIST_TILE_W:HEAD_W] = self._augment_single_wrist_tile(
                mosaic[HEAD_H:, WRIST_TILE_W:HEAD_W], params, E_right, caps_for_right, bundle["table_rgb_med"]
            )
        else:
            wr_sub = mosaic[HEAD_H::2, :HEAD_W:2].astype(np.float32)
            w_wood = self._bare_wood_mask(wr_sub)
            gain_w = np.array(params.wrist_wood_gain_fallback, dtype=np.float32).reshape(1, 1, 3)
            wr_tinted = np.clip(wr_sub * gain_w, 0.0, 255.0)
            fg_wr = np.clip(wr_sub * params.fg_bounce_tint[None, None, :], 0.0, 255.0)
            blend_w = (0.78 * w_wood)[..., None]
            wr_out_sub = np.clip(fg_wr * (1.0 - blend_w) + wr_tinted * blend_w, 0.0, 255.0).astype(np.uint8)
            out[HEAD_H:, :HEAD_W] = wr_out_sub.repeat(2, axis=0).repeat(2, axis=1)

        return out


# --------------------------------------------------------------------------- Clip-Consistent Photometric Bridge


_BRIDGE_GRID_CACHE: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_bridge_grids(height: int, width: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (int(height), int(width))
    cached = _BRIDGE_GRID_CACHE.get(key)
    if cached is not None:
        return cached
    y = torch.linspace(0.5 / height, 1.0 - 0.5 / height, height, dtype=torch.float32)[:, None].expand(height, width)
    x = torch.linspace(0.5 / width, 1.0 - 0.5 / width, width, dtype=torch.float32)[None, :].expand(height, width)
    head_mask = y < HEAD_Y_SPLIT
    left_mask = (~head_mask) & (x < 0.5)
    right_mask = (~head_mask) & (x >= 0.5)
    ty = torch.where(
        head_mask,
        (y / HEAD_Y_SPLIT) - 0.5,
        ((y - HEAD_Y_SPLIT) / (1.0 - HEAD_Y_SPLIT)) - 0.5,
    )
    tx = torch.where(
        head_mask,
        x - 0.5,
        torch.where(left_mask, (x / 0.5) - 0.5, ((x - 0.5) / 0.5) - 0.5),
    )
    tile_id = torch.zeros((height, width), dtype=torch.int8)
    tile_id[left_mask] = 1
    tile_id[right_mask] = 2
    val = (y.contiguous(), x.contiguous(), ty.contiguous(), tx.contiguous(), tile_id.contiguous())
    _BRIDGE_GRID_CACHE[key] = val
    return val


@dataclass(frozen=True)
class BridgeTintBox:
    y0: float
    y1: float
    x0: float
    x1: float
    rgb_scale: tuple[float, float, float]
    alpha: float
    feather: float


@dataclass(frozen=True)
class ClipPhotoBridgeParams:
    color_matrix: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    color_bias: tuple[float, float, float]
    exposure_gain: float
    gamma: float
    sampled_hue_deg: float
    left_wrist_bridge: tuple[float, float, float, float, float, float]
    right_wrist_bridge: tuple[float, float, float, float, float, float]
    tile_gradients: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
    tint_boxes: tuple[BridgeTintBox, ...]


def _rodrigues_gray_axis(angle_rad: float) -> np.ndarray:
    u = np.array([1.0, 1.0, 1.0], dtype=np.float64) / math.sqrt(3.0)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    ux, uy, uz = u
    K = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return c * np.eye(3) + (1.0 - c) * np.outer(u, u) + s * K


def _compose_linear_color(
    *,
    temp: float,
    tint: float,
    hue_deg: float,
    sat: float,
    contrast: float,
    bias_scalar: float,
) -> tuple[np.ndarray, float]:
    lum_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    wb = np.array([math.exp(temp), math.exp(tint), math.exp(-temp)], dtype=np.float64)
    wb = wb / float(np.dot(wb, lum_w))
    M_wb = np.diag(wb)
    M_hue = _rodrigues_gray_axis(math.radians(hue_deg))
    M_sat = sat * np.eye(3) + (1.0 - sat) * np.tile(lum_w[None, :], (3, 1))
    M_total = contrast * (M_sat @ M_hue @ M_wb)
    b_val = 0.5 * (1.0 - contrast) + bias_scalar
    return M_total, float(b_val)


def sample_clip_photo_bridge(
    rng: np.random.Generator | None = None,
    *,
    p: float = 0.55,
    ev_range: tuple[float, float] = (-0.30, 0.30),
    temp_range: tuple[float, float] = (-0.15, 0.15),
    tint_range: tuple[float, float] = (-0.045, 0.045),
    contrast_range: tuple[float, float] = (0.85, 1.20),
    brightness_bias_range: tuple[float, float] = (-0.04, 0.04),
    saturation_range: tuple[float, float] = (0.80, 1.24),
    hue_deg_range: tuple[float, float] = (-3.0, 3.0),
    gamma_range: tuple[float, float] = (0.86, 1.15),
    wrist_bridge_ev: float = 0.14,
    wrist_bridge_temp: float = 0.07,
    wrist_bridge_contrast: tuple[float, float] = (0.88, 1.14),
    wrist_bridge_sat: tuple[float, float] = (0.88, 1.12),
    wrist_bridge_gamma: tuple[float, float] = (0.92, 1.08),
    grad_prob: float = 0.80,
    grad_strength: float = 0.20,
    vignette_range: tuple[float, float] = (-0.08, 0.16),
    table_tint_prob: float = 0.50,
    disable_2d_overlays: bool = False,
) -> ClipPhotoBridgeParams | None:
    """Sample clip-consistent photometric bridge parameters (bounded `abs(hue_deg) <= 3.0`)."""
    lo_h, hi_h = float(hue_deg_range[0]), float(hue_deg_range[1])
    if lo_h > hi_h:
        raise ValueError(f"Invalid hue_deg_range: {hue_deg_range}")
    if max(abs(lo_h), abs(hi_h)) > MAX_ALLOWED_HUE_DEG + 1e-6:
        raise ValueError(f"hue_deg_range={hue_deg_range} exceeds +/-{MAX_ALLOWED_HUE_DEG} deg")
    if rng is None:
        rng = np.random.default_rng()
    if p <= 0.0 or (p < 1.0 and float(rng.random()) >= float(p)):
        return None

    ev = float(rng.uniform(ev_range[0], ev_range[1]))
    exposure_gain = float(2.0**ev)
    temp = float(rng.uniform(temp_range[0], temp_range[1]))
    tint = float(rng.uniform(tint_range[0], tint_range[1]))
    hue_deg = float(np.clip(rng.uniform(lo_h, hi_h), -MAX_ALLOWED_HUE_DEG, MAX_ALLOWED_HUE_DEG))
    sat = float(rng.uniform(saturation_range[0], saturation_range[1]))
    contrast = float(rng.uniform(contrast_range[0], contrast_range[1]))
    bias_scalar = float(rng.uniform(brightness_bias_range[0], brightness_bias_range[1]))
    gamma = float(rng.uniform(gamma_range[0], gamma_range[1]))

    M_total, b_val = _compose_linear_color(
        temp=temp, tint=tint, hue_deg=hue_deg, sat=sat, contrast=contrast, bias_scalar=bias_scalar
    )
    color_matrix = tuple(tuple(float(M_total[r, c]) for c in range(3)) for r in range(3))
    color_bias = (b_val, b_val, b_val)

    def _sample_wrist_delta() -> tuple[float, float, float, float, float, float]:
        return (
            float(rng.uniform(-wrist_bridge_ev, wrist_bridge_ev)),
            float(rng.uniform(-wrist_bridge_temp, wrist_bridge_temp)),
            float(rng.uniform(wrist_bridge_contrast[0], wrist_bridge_contrast[1])),
            float(rng.uniform(wrist_bridge_sat[0], wrist_bridge_sat[1])),
            float(rng.uniform(wrist_bridge_gamma[0], wrist_bridge_gamma[1])),
            float(rng.uniform(-0.025, 0.025)),
        )

    left_w = _sample_wrist_delta()
    right_w = _sample_wrist_delta()

    if float(rng.random()) < grad_prob:
        gx_h = float(rng.uniform(-grad_strength, grad_strength))
        gy_h = float(rng.uniform(-grad_strength, grad_strength))
        vig_h = float(rng.uniform(vignette_range[0], vignette_range[1]))
        gx_l = float(np.clip(gx_h + rng.uniform(-0.07, 0.07), -0.26, 0.26))
        gy_l = float(np.clip(gy_h + rng.uniform(-0.07, 0.07), -0.26, 0.26))
        vig_l = float(np.clip(vig_h + rng.uniform(-0.05, 0.05), -0.10, 0.22))
        gx_r = float(np.clip(gx_h + rng.uniform(-0.07, 0.07), -0.26, 0.26))
        gy_r = float(np.clip(gy_h + rng.uniform(-0.07, 0.07), -0.26, 0.26))
        vig_r = float(np.clip(vig_h + rng.uniform(-0.05, 0.05), -0.10, 0.22))
        tile_gradients = ((gx_h, gy_h, vig_h), (gx_l, gy_l, vig_l), (gx_r, gy_r, vig_r))
    else:
        tile_gradients = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    tint_boxes: list[BridgeTintBox] = []
    if (not disable_2d_overlays) and float(rng.random()) < table_tint_prob:
        n_tints = int(rng.integers(1, 3))
        for _ in range(n_tints):
            mode = int(rng.integers(0, 3))
            if mode == 0:
                y0 = float(rng.uniform(0.0, 0.14)) * HEAD_Y_SPLIT
                y1 = min(0.42 * HEAD_Y_SPLIT, y0 + float(rng.uniform(0.14, 0.28)) * HEAD_Y_SPLIT)
                x0 = float(rng.uniform(0.0, 0.45))
                x1 = min(1.0, x0 + float(rng.uniform(0.28, 0.60)))
            elif mode == 1:
                y0 = float(rng.uniform(0.28, 0.68)) * HEAD_Y_SPLIT
                y1 = min(HEAD_Y_SPLIT, y0 + float(rng.uniform(0.18, 0.38)) * HEAD_Y_SPLIT)
                if float(rng.random()) < 0.5:
                    x0, x1 = 0.0, float(rng.uniform(0.24, 0.44))
                else:
                    x0, x1 = float(rng.uniform(0.56, 0.76)), 1.0
            else:
                is_right = bool(rng.integers(0, 2))
                x_base = 0.5 if is_right else 0.0
                y0 = HEAD_Y_SPLIT + float(rng.uniform(0.0, 0.48)) * (1.0 - HEAD_Y_SPLIT)
                y1 = min(1.0, y0 + float(rng.uniform(0.25, 0.52)) * (1.0 - HEAD_Y_SPLIT))
                x0 = x_base + float(rng.uniform(0.0, 0.22))
                x1 = min(x_base + 0.5, x0 + float(rng.uniform(0.16, 0.34)))
            tint_boxes.append(
                BridgeTintBox(
                    y0=float(y0),
                    y1=float(y1),
                    x0=float(x0),
                    x1=float(x1),
                    rgb_scale=(
                        float(rng.uniform(0.84, 1.18)),
                        float(rng.uniform(0.84, 1.18)),
                        float(rng.uniform(0.84, 1.18)),
                    ),
                    alpha=float(rng.uniform(0.22, 0.52)),
                    feather=float(rng.uniform(0.02, 0.05)),
                )
            )

    return ClipPhotoBridgeParams(
        color_matrix=color_matrix,
        color_bias=color_bias,
        exposure_gain=exposure_gain,
        gamma=gamma,
        sampled_hue_deg=hue_deg,
        left_wrist_bridge=left_w,
        right_wrist_bridge=right_w,
        tile_gradients=tile_gradients,
        tint_boxes=tuple(tint_boxes),
    )


def _apply_wrist_bridge_inplace(
    x: torch.Tensor,
    wrist_delta: tuple[float, float, float, float, float, float],
    row_start: int,
    col_start: int,
    col_end: int,
) -> None:
    ev_d, wb_d, cont_m, sat_m, gam_m, bias_d = wrist_delta
    tile = x[:, :, row_start:, col_start:col_end]
    M_w, b_w = _compose_linear_color(
        temp=wb_d, tint=0.0, hue_deg=0.0, sat=sat_m, contrast=cont_m, bias_scalar=bias_d
    )
    M_t = torch.tensor(M_w * (2.0**ev_d), device=x.device, dtype=torch.float32)
    tile = torch.einsum("oc,nchw->nohw", M_t, tile) + float(b_w)
    tile = tile.clamp_(0.0, 1.0)
    if abs(gam_m - 1.0) > 1e-5:
        tile = tile.clamp_(1e-6, 1.0).pow_(float(gam_m))
    x[:, :, row_start:, col_start:col_end] = tile


def apply_clip_photo_bridge_tensor(
    frames_01: torch.Tensor,
    params: ClipPhotoBridgeParams | None,
    *,
    is_mosaic: bool = True,
) -> torch.Tensor:
    """Apply clip-consistent photometric bridge to `[N, 3, H, W]` or `[3, H, W]` tensor in `[0, 1]`."""
    if params is None:
        return frames_01

    squeeze = False
    if frames_01.ndim == 3:
        frames_01 = frames_01.unsqueeze(0)
        squeeze = True
    if frames_01.ndim != 4 or frames_01.shape[1] != 3:
        raise ValueError(f"Expected [N, 3, H, W] or [3, H, W], got {tuple(frames_01.shape)}")

    device = frames_01.device
    dtype = frames_01.dtype
    x = frames_01.float()
    _, _, height, width = x.shape

    M = torch.tensor(params.color_matrix, device=device, dtype=torch.float32) * float(params.exposure_gain)
    b = torch.tensor(params.color_bias, device=device, dtype=torch.float32).view(1, 3, 1, 1)
    x = torch.einsum("oc,nchw->nohw", M, x) + b

    y_norm, x_norm, ty, tx, tile_id = _get_bridge_grids(height, width)
    y_norm = y_norm.to(device=device)
    x_norm = x_norm.to(device=device)

    if is_mosaic:
        ty_d = ty.to(device=device)
        tx_d = tx.to(device=device)
        tid_d = tile_id.to(device=device)
        r2 = tx_d * tx_d + ty_d * ty_d
        gain = torch.ones((height, width), device=device, dtype=torch.float32)
        for tid, (gx, gy, vig) in enumerate(params.tile_gradients):
            if gx != 0.0 or gy != 0.0 or vig != 0.0:
                t_gain = (1.0 + gx * tx_d + gy * ty_d - vig * r2).clamp_(0.74, 1.26)
                gain = torch.where(tid_d == tid, t_gain, gain)
        gain_rgb = gain.unsqueeze(0).expand(3, height, width).clone()
        for box in params.tint_boxes:
            f = max(box.feather, 1e-4)
            my = ((y_norm - box.y0) / f).clamp(0.0, 1.0) * ((box.y1 - y_norm) / f).clamp(0.0, 1.0)
            mx = ((x_norm - box.x0) / f).clamp(0.0, 1.0) * ((box.x1 - x_norm) / f).clamp(0.0, 1.0)
            mask = (my * mx) * float(box.alpha)
            scale = torch.tensor(box.rgb_scale, device=device, dtype=torch.float32).view(3, 1, 1)
            gain_rgb = gain_rgb * (1.0 + mask.unsqueeze(0) * (scale - 1.0))
    else:
        gx_h, gy_h, vig_h = params.tile_gradients[0]
        ty_h = y_norm - 0.5
        tx_h = x_norm - 0.5
        r2_h = tx_h * tx_h + ty_h * ty_h
        if gx_h != 0.0 or gy_h != 0.0 or vig_h != 0.0:
            gain = (1.0 + gx_h * tx_h + gy_h * ty_h - vig_h * r2_h).clamp_(0.74, 1.26)
        else:
            gain = torch.ones((height, width), device=device, dtype=torch.float32)
        gain_rgb = gain.unsqueeze(0).expand(3, height, width).clone()

    x = (x * gain_rgb.clamp_(0.58, 1.42).unsqueeze(0)).clamp_(0.0, 1.0)

    if abs(params.gamma - 1.0) > 1e-5:
        x = x.clamp_(1e-6, 1.0).pow_(float(params.gamma))

    if is_mosaic:
        row_split = int(round(height * HEAD_Y_SPLIT))
        col_mid = width // 2
        if row_split < height and col_mid > 0:
            _apply_wrist_bridge_inplace(x, params.left_wrist_bridge, row_split, 0, col_mid)
            _apply_wrist_bridge_inplace(x, params.right_wrist_bridge, row_split, col_mid, width)

    x = x.clamp_(0.0, 1.0).to(dtype=dtype)
    return x[0] if squeeze else x


def apply_clip_photo_bridge_pils(
    images: Sequence[Image.Image],
    params: ClipPhotoBridgeParams | None,
    *,
    all_mosaic: bool = True,
) -> list[Image.Image]:
    """Apply identical `ClipPhotoBridgeParams` across a list of PIL RGB mosaic frames."""
    if params is None or not images:
        return list(images)
    sizes = {img.size for img in images}
    if all_mosaic and len(sizes) == 1:
        arr = np.stack([np.asarray(img, dtype=np.uint8) for img in images], axis=0)
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
        t_aug = apply_clip_photo_bridge_tensor(t, params, is_mosaic=True)
        u8 = t_aug.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        return [Image.fromarray(u8[i]) for i in range(len(images))]
    out: list[Image.Image] = []
    for idx, img in enumerate(images):
        arr = np.asarray(img, dtype=np.uint8)
        t = torch.from_numpy(arr.copy()).permute(2, 0, 1).float().mul_(1.0 / 255.0)
        t_aug = apply_clip_photo_bridge_tensor(t, params, is_mosaic=(all_mosaic or idx == 0))
        u8 = t_aug.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8).permute(1, 2, 0).numpy()
        out.append(Image.fromarray(u8))
    return out
