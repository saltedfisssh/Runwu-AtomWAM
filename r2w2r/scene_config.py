"""Generic tabletop geometry, camera calibration, and physics configuration for offline R2W2R."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np

from runwu_atomwam.visual_aug import (
    DEFAULT_E_HEAD,
    DEFAULT_T_LINK6_WRIST_CAM_LEFT,
    DEFAULT_T_LINK6_WRIST_CAM_RIGHT,
    DEFAULT_T_WORLD_LEFT_BASE,
    DEFAULT_T_WORLD_RIGHT_BASE,
)


@dataclass
class SceneObjectSpec:
    """Generic rigid object specification for a config-driven R2W2R tabletop scene."""

    name: str
    mesh_path: str = ""
    primitive: str = "box"
    size_xyz: tuple[float, float, float] = (0.04, 0.04, 0.04)
    init_xy: tuple[float, float] = (0.0, 0.0)
    init_yaw_rad: float = 0.0
    mass_kg: float = 0.04
    static_friction: float = 1.5
    dynamic_friction: float = 1.3
    restitution: float = 0.0
    srgb: tuple[float, float, float] = (0.85, 0.25, 0.20)
    roughness: float = 0.35
    is_static: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mesh_path": self.mesh_path,
            "primitive": self.primitive,
            "size_xyz": list(self.size_xyz),
            "init_xy": list(self.init_xy),
            "init_yaw_rad": float(self.init_yaw_rad),
            "mass_kg": float(self.mass_kg),
            "static_friction": float(self.static_friction),
            "dynamic_friction": float(self.dynamic_friction),
            "restitution": float(self.restitution),
            "srgb": list(self.srgb),
            "roughness": float(self.roughness),
            "is_static": bool(self.is_static),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SceneObjectSpec:
        return cls(
            name=str(raw["name"]),
            mesh_path=str(raw.get("mesh_path", "")),
            primitive=str(raw.get("primitive", "box")),
            size_xyz=tuple(float(v) for v in raw.get("size_xyz", (0.04, 0.04, 0.04))),
            init_xy=tuple(float(v) for v in raw.get("init_xy", (0.0, 0.0))),
            init_yaw_rad=float(raw.get("init_yaw_rad", 0.0)),
            mass_kg=float(raw.get("mass_kg", 0.04)),
            static_friction=float(raw.get("static_friction", 1.5)),
            dynamic_friction=float(raw.get("dynamic_friction", 1.3)),
            restitution=float(raw.get("restitution", 0.0)),
            srgb=tuple(float(v) for v in raw.get("srgb", (0.85, 0.25, 0.20))),
            roughness=float(raw.get("roughness", 0.35)),
            is_static=bool(raw.get("is_static", False)),
        )


@dataclass
class TabletopSceneConfig:
    """Task-agnostic tabletop twin scene, camera, robot, and physics configuration."""

    scene_name: str = "generic_tabletop"
    instruction: str = ""

    # Tabletop geometry (meters)
    z_table: float = 0.7660
    table_size_x: float = 1.410
    table_size_y: float = 1.010
    table_thickness: float = 0.040

    # Dual-arm calibrated transforms and gripper geometry
    T_world_left_base: np.ndarray = field(default_factory=lambda: DEFAULT_T_WORLD_LEFT_BASE.copy())
    T_world_right_base: np.ndarray = field(default_factory=lambda: DEFAULT_T_WORLD_RIGHT_BASE.copy())
    T_link6_wrist_cam_left: np.ndarray = field(default_factory=lambda: DEFAULT_T_LINK6_WRIST_CAM_LEFT.copy())
    T_link6_wrist_cam_right: np.ndarray = field(default_factory=lambda: DEFAULT_T_LINK6_WRIST_CAM_RIGHT.copy())
    gripper_max_stroke_m: float = 0.044

    # Camera intrinsics & head pose
    img_width: int = 640
    img_height: int = 480
    head_fx: float = 288.13254097
    head_fy: float = 288.13254097
    wrist_fx: float = 397.04127893
    wrist_fy: float = 397.04127893
    T_world_head_cam: np.ndarray = field(default_factory=lambda: DEFAULT_E_HEAD.copy())

    # Physics & PD controller (25 Hz control, 200 Hz PhysX substeps)
    control_hz: float = 25.0
    physics_substeps: int = 8
    arm_stiffness: float = 16000.0
    arm_damping: float = 1400.0
    arm_max_force: float = 800.0
    gripper_stiffness: float = 2600.0
    gripper_damping: float = 140.0
    gripper_max_force: float = 60.0
    finger_static_friction: float = 1.75
    finger_dynamic_friction: float = 1.50

    # Optional asset paths (all configured externally via JSON or CLI)
    robot_urdf_path: str = ""
    robot_mesh_root: str = ""
    table_texture_path: str = ""
    back_wall_texture_path: str = ""
    floor_texture_path: str = ""
    head_bg_plate_path: str = ""
    color_calibration_path: str = ""

    # Lighting & surface properties
    table_roughness: float = 0.34
    dome_intensity: float = 580.0
    key_light_intensity: float = 1350.0
    key_light_pos: tuple[float, float, float] = (0.0, -0.05, 2.25)
    fill_light_intensity: float = 880.0
    fill_light_pos: tuple[float, float, float] = (0.85, -0.25, 2.05)

    # Config-driven scene objects
    objects: list[SceneObjectSpec] = field(default_factory=list)

    @property
    def K_head(self) -> np.ndarray:
        return np.array(
            [[self.head_fx, 0.0, 0.5 * self.img_width], [0.0, self.head_fy, 0.5 * self.img_height], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def K_wrist(self) -> np.ndarray:
        return np.array(
            [[self.wrist_fx, 0.0, 0.5 * self.img_width], [0.0, self.wrist_fy, 0.5 * self.img_height], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_name": self.scene_name,
            "instruction": self.instruction,
            "z_table": float(self.z_table),
            "table_size_x": float(self.table_size_x),
            "table_size_y": float(self.table_size_y),
            "table_thickness": float(self.table_thickness),
            "T_world_left_base": self.T_world_left_base.tolist(),
            "T_world_right_base": self.T_world_right_base.tolist(),
            "T_link6_wrist_cam_left": self.T_link6_wrist_cam_left.tolist(),
            "T_link6_wrist_cam_right": self.T_link6_wrist_cam_right.tolist(),
            "gripper_max_stroke_m": float(self.gripper_max_stroke_m),
            "img_width": int(self.img_width),
            "img_height": int(self.img_height),
            "head_fx": float(self.head_fx),
            "head_fy": float(self.head_fy),
            "wrist_fx": float(self.wrist_fx),
            "wrist_fy": float(self.wrist_fy),
            "T_world_head_cam": self.T_world_head_cam.tolist(),
            "control_hz": float(self.control_hz),
            "physics_substeps": int(self.physics_substeps),
            "arm_stiffness": float(self.arm_stiffness),
            "arm_damping": float(self.arm_damping),
            "arm_max_force": float(self.arm_max_force),
            "gripper_stiffness": float(self.gripper_stiffness),
            "gripper_damping": float(self.gripper_damping),
            "gripper_max_force": float(self.gripper_max_force),
            "finger_static_friction": float(self.finger_static_friction),
            "finger_dynamic_friction": float(self.finger_dynamic_friction),
            "robot_urdf_path": self.robot_urdf_path,
            "robot_mesh_root": self.robot_mesh_root,
            "table_texture_path": self.table_texture_path,
            "back_wall_texture_path": self.back_wall_texture_path,
            "floor_texture_path": self.floor_texture_path,
            "head_bg_plate_path": self.head_bg_plate_path,
            "color_calibration_path": self.color_calibration_path,
            "table_roughness": float(self.table_roughness),
            "dome_intensity": float(self.dome_intensity),
            "key_light_intensity": float(self.key_light_intensity),
            "key_light_pos": list(self.key_light_pos),
            "fill_light_intensity": float(self.fill_light_intensity),
            "fill_light_pos": list(self.fill_light_pos),
            "objects": [obj.to_dict() for obj in self.objects],
        }


_MATRIX_FIELDS = frozenset(
    {
        "T_world_left_base",
        "T_world_right_base",
        "T_link6_wrist_cam_left",
        "T_link6_wrist_cam_right",
        "T_world_head_cam",
    }
)
_TUPLE3_FIELDS = frozenset({"key_light_pos", "fill_light_pos"})


def load_scene_config(config_path: str | Path | None = None, **overrides: Any) -> TabletopSceneConfig:
    """Load `TabletopSceneConfig` from an optional JSON file and apply explicit overrides."""
    cfg = TabletopSceneConfig()
    if config_path is not None:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        for key, val in raw.items():
            if key == "objects":
                cfg.objects = [SceneObjectSpec.from_dict(item) for item in val]
            elif key in _MATRIX_FIELDS:
                setattr(cfg, key, np.asarray(val, dtype=np.float64))
            elif key in _TUPLE3_FIELDS:
                setattr(cfg, key, tuple(float(v) for v in val))
            elif hasattr(cfg, key):
                setattr(cfg, key, val)
            else:
                raise ValueError(f"Unknown TabletopSceneConfig key in {config_path}: {key}")
    for key, val in overrides.items():
        if not hasattr(cfg, key):
            raise ValueError(f"Unknown TabletopSceneConfig override: {key}")
        if key in _MATRIX_FIELDS:
            val = np.asarray(val, dtype=np.float64)
        setattr(cfg, key, val)
    return cfg


def save_scene_config(cfg: TabletopSceneConfig, output_path: str | Path) -> Path:
    """Serialize `TabletopSceneConfig` to formatted JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg.to_dict(), indent=2) + "\n", encoding="utf-8")
    return out
