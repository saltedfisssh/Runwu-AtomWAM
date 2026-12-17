"""Standalone Isaac Sim RTX digital twin environment wrapper for offline R2W2R.

All `isaacsim`, `omni.*`, and `pxr` dependencies are lazily imported inside runtime methods so this
module can be imported cleanly on CPU-only machines without an Isaac Sim installation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .hybrid_composite import ColorCalibrationConfig, HybridCompositor, compute_depth_diff_foreground_mask
from .scene_config import SceneObjectSpec, TabletopSceneConfig


def _srgb_to_linear(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    out = []
    for c in rgb:
        c = max(0.0, min(1.0, float(c)))
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (out[0], out[1], out[2])


def _set_prim_xform_mat4(prim: Any, T: np.ndarray) -> None:
    from pxr import Gf, UsdGeom

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    op = xf.AddTransformOp()
    M = Gf.Matrix4d(*[float(v) for v in np.asarray(T, dtype=np.float64).T.reshape(-1)])
    op.Set(M)


@dataclass
class TwinStepTelemetry:
    """Per-step physics state telemetry read back from the digital twin."""

    sim_step: int
    left_q: np.ndarray
    left_g: float
    right_q: np.ndarray
    right_g: float
    object_positions: dict[str, tuple[float, float, float]]


class TabletopTwinEnv:
    """Config-driven dual-arm tabletop digital twin running on Isaac Sim RTX.

    Supports arbitrary rigid scenes described by `TabletopSceneConfig`, dual-arm PD control at
    `cfg.control_hz`, and hybrid foreground-background rendering via `HybridCompositor`.
    """

    def __init__(
        self,
        cfg: TabletopSceneConfig,
        *,
        work_dir: str | Path,
        headless: bool = True,
        enable_cameras: bool = True,
    ) -> None:
        self.cfg = cfg
        self.work_dir = Path(work_dir).expanduser().resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.headless = bool(headless)
        self.enable_cameras = bool(enable_cameras)

        self._sim_app: Any = None
        self._world: Any = None
        self._stage: Any = None
        self._left_arm: Any = None
        self._right_arm: Any = None
        self._objects: dict[str, Any] = {}
        self._rgb_annotators: dict[str, Any] = {}
        self._depth_annot_head: Any = None
        self._empty_head_depth: np.ndarray | None = None
        self._sim_step: int = 0

        calib = (
            ColorCalibrationConfig.from_json(cfg.color_calibration_path)
            if cfg.color_calibration_path and Path(cfg.color_calibration_path).is_file()
            else ColorCalibrationConfig()
        )
        self.compositor = HybridCompositor(calibration=calib)
        if cfg.head_bg_plate_path and Path(cfg.head_bg_plate_path).is_file():
            self.compositor.load_background_plate(cfg.head_bg_plate_path, size_wh=(cfg.img_width, cfg.img_height))

    def launch(self) -> None:
        """Start Isaac Sim, build the tabletop/lighting/robot/object USD stage, and initialize cameras."""
        from isaacsim import SimulationApp

        self._sim_app = SimulationApp({"headless": self.headless})
        import omni.usd
        from isaacsim.core.api import World

        dt = 1.0 / (float(self.cfg.control_hz) * int(self.cfg.physics_substeps))
        self._world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=1.0 / float(self.cfg.control_hz))
        self._stage = omni.usd.get_context().get_stage()

        self._build_lighting()
        self._build_table()
        self._build_robots()
        self._build_objects()
        if self.enable_cameras:
            self._build_cameras()
        self._world.reset()

    def _build_lighting(self) -> None:
        from pxr import Gf, UsdGeom, UsdLux

        dome = UsdLux.DomeLight.Define(self._stage, "/World/Lights/DomeLight")
        dome.CreateIntensityAttr(float(self.cfg.dome_intensity))

        for name, pos, intensity in (
            ("KeyLight", self.cfg.key_light_pos, self.cfg.key_light_intensity),
            ("FillLight", self.cfg.fill_light_pos, self.cfg.fill_light_intensity),
        ):
            light = UsdLux.SphereLight.Define(self._stage, f"/World/Lights/{name}")
            light.CreateIntensityAttr(float(intensity))
            light.CreateRadiusAttr(0.35)
            UsdGeom.XformCommonAPI(light.GetPrim()).SetTranslate(Gf.Vec3d(*[float(v) for v in pos]))

    def _build_table(self) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics

        cube = UsdGeom.Cube.Define(self._stage, "/World/Table")
        cube.CreateSizeAttr(1.0)
        xf = UsdGeom.XformCommonAPI(cube.GetPrim())
        xf.SetTranslate(Gf.Vec3d(0.0, 0.0, float(self.cfg.z_table) - 0.5 * float(self.cfg.table_thickness)))
        xf.SetScale(Gf.Vec3f(float(self.cfg.table_size_x), float(self.cfg.table_size_y), float(self.cfg.table_thickness)))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())

    def _build_robots(self) -> None:
        if not self.cfg.robot_urdf_path:
            return
        import omni.kit.commands
        from isaacsim.core.prims import SingleArticulation

        from .urdf_prep import build_runtime_robot_urdf

        prepared = build_runtime_robot_urdf(
            self.cfg.robot_urdf_path,
            self.cfg.robot_mesh_root or Path(self.cfg.robot_urdf_path).parent,
            self.work_dir / "robot_runtime.urdf",
        )
        usd_path = self.work_dir / "robot_runtime.usd"
        if not usd_path.is_file():
            omni.kit.commands.execute(
                "URDFParseAndImportFile",
                urdf_path=str(prepared),
                dest_path=str(usd_path),
            )

        for name, prim_path, T_base in (
            ("left_arm", "/World/RobotLeft", self.cfg.T_world_left_base),
            ("right_arm", "/World/RobotRight", self.cfg.T_world_right_base),
        ):
            prim = self._stage.DefinePrim(prim_path, "Xform")
            prim.GetReferences().AddReference(str(usd_path))
            _set_prim_xform_mat4(prim, T_base)
            arm = SingleArticulation(prim_path=prim_path, name=name)
            self._world.scene.add(arm)
            if name == "left_arm":
                self._left_arm = arm
            else:
                self._right_arm = arm

    def _build_objects(self) -> None:
        from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

        for spec in self.cfg.objects:
            prim_path = f"/World/Objects/{spec.name}"
            if spec.primitive == "cylinder":
                geom = UsdGeom.Cylinder.Define(self._stage, prim_path)
                geom.CreateRadiusAttr(0.5 * float(spec.size_xyz[0]))
                geom.CreateHeightAttr(float(spec.size_xyz[2]))
            else:
                geom = UsdGeom.Cube.Define(self._stage, prim_path)
                geom.CreateSizeAttr(1.0)
                UsdGeom.XformCommonAPI(geom.GetPrim()).SetScale(Gf.Vec3f(*[float(v) for v in spec.size_xyz]))
            prim = geom.GetPrim()
            z_center = float(self.cfg.z_table) + 0.5 * float(spec.size_xyz[2])
            UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(float(spec.init_xy[0]), float(spec.init_xy[1]), z_center))
            UsdPhysics.CollisionAPI.Apply(prim)
            if not spec.is_static:
                UsdPhysics.RigidBodyAPI.Apply(prim)
                mass_api = UsdPhysics.MassAPI.Apply(prim)
                mass_api.CreateMassAttr(float(spec.mass_kg))
            mat_path = f"/World/Looks/{spec.name}_Mat"
            mat = UsdShade.Material.Define(self._stage, mat_path)
            shader = UsdShade.Shader.Define(self._stage, f"{mat_path}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*_srgb_to_linear(spec.srgb)))
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(spec.roughness))
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI(prim).Bind(mat)
            self._objects[spec.name] = prim

    def _build_cameras(self) -> None:
        import omni.replicator.core as rep
        from pxr import UsdGeom

        head_cam = UsdGeom.Camera.Define(self._stage, "/World/Cameras/cam_head")
        _set_prim_xform_mat4(head_cam.GetPrim(), self.cfg.T_world_head_cam)
        rp_head = rep.create.render_product("/World/Cameras/cam_head", (self.cfg.img_width, self.cfg.img_height))
        rgb_head = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb_head.attach([rp_head])
        depth_head = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
        depth_head.attach([rp_head])
        self._rgb_annotators["cam_head"] = rgb_head
        self._depth_annot_head = depth_head

    def reset_episode(
        self,
        *,
        left_q: np.ndarray | None = None,
        left_g: float = 1.0,
        right_q: np.ndarray | None = None,
        right_g: float = 1.0,
        object_poses: dict[str, tuple[float, float, float]] | None = None,
    ) -> None:
        """Reset robots and config-driven rigid objects to initial poses."""
        if self._world is None:
            raise RuntimeError("Call launch() before reset_episode()")
        self._world.reset()
        self._sim_step = 0
        if object_poses:
            from pxr import Gf, UsdGeom

            for name, (x, y, z) in object_poses.items():
                prim = self._objects.get(name)
                if prim is not None:
                    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(float(x), float(y), float(z)))
        if left_q is not None and self._left_arm is not None:
            self._apply_arm_target(self._left_arm, left_q, left_g)
        if right_q is not None and self._right_arm is not None:
            self._apply_arm_target(self._right_arm, right_q, right_g)

    def _apply_arm_target(self, arm: Any, q6: np.ndarray, g01: float) -> None:
        stroke = float(np.clip(g01, 0.0, 1.0)) * float(self.cfg.gripper_max_stroke_m)
        target = np.concatenate([np.asarray(q6, dtype=np.float32)[:6], np.array([stroke, stroke], dtype=np.float32)])
        arm.set_joint_position_targets(target)

    def step_control(self, action14: np.ndarray) -> TwinStepTelemetry:
        """Advance physics by one `1 / cfg.control_hz` control tick with `cfg.physics_substeps` substeps."""
        if self._world is None:
            raise RuntimeError("Call launch() before step_control()")
        a = np.asarray(action14, dtype=np.float64)
        if self._left_arm is not None:
            self._apply_arm_target(self._left_arm, a[:6], float(a[6]))
        if self._right_arm is not None:
            self._apply_arm_target(self._right_arm, a[7:13], float(a[13]))
        for _ in range(int(self.cfg.physics_substeps)):
            self._world.step(render=False)
        self._sim_step += 1
        return self.read_telemetry()

    def read_telemetry(self) -> TwinStepTelemetry:
        def _read_arm(arm: Any) -> tuple[np.ndarray, float]:
            if arm is None:
                return np.zeros(6, dtype=np.float64), 1.0
            jp = np.asarray(arm.get_joint_positions(), dtype=np.float64)
            g = float(np.clip(jp[6] / max(self.cfg.gripper_max_stroke_m, 1e-6), 0.0, 1.0)) if len(jp) > 6 else 1.0
            return jp[:6].copy(), g

        lq, lg = _read_arm(self._left_arm)
        rq, rg = _read_arm(self._right_arm)
        obj_pos: dict[str, tuple[float, float, float]] = {}
        if self._objects:
            from pxr import UsdGeom

            for name, prim in self._objects.items():
                mat = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0.0)
                tr = mat.ExtractTranslation()
                obj_pos[name] = (float(tr[0]), float(tr[1]), float(tr[2]))
        return TwinStepTelemetry(
            sim_step=self._sim_step,
            left_q=lq,
            left_g=lg,
            right_q=rq,
            right_g=rg,
            object_positions=obj_pos,
        )

    def render_views(self, settle_subframes: int = 1) -> dict[str, np.ndarray]:
        """Render and hybrid-composite RGB views from the active twin cameras."""
        if not self.enable_cameras or "cam_head" not in self._rgb_annotators:
            raise RuntimeError("Cameras are not initialized on TabletopTwinEnv")
        import omni.replicator.core as rep

        rep.orchestrator.step(delta_time=0.0, rt_subframes=max(1, int(settle_subframes)), pause_timeline=False)
        raw_head = np.ascontiguousarray(self._rgb_annotators["cam_head"].get_data()[:, :, :3], dtype=np.uint8)
        fg_mask = np.ones(raw_head.shape[:2], dtype=bool)
        if self._depth_annot_head is not None and self._empty_head_depth is not None:
            d_cur = np.asarray(self._depth_annot_head.get_data(), dtype=np.float32)
            if d_cur.ndim == 3:
                d_cur = d_cur[:, :, 0]
            if d_cur.shape == raw_head.shape[:2]:
                fg_mask = compute_depth_diff_foreground_mask(d_cur, self._empty_head_depth)
        views: dict[str, np.ndarray] = {"cam_head": self.compositor.composite_head(raw_head, fg_mask)}
        for cam_key in ("cam_left_wrist", "cam_right_wrist"):
            if cam_key in self._rgb_annotators:
                raw_w = np.ascontiguousarray(self._rgb_annotators[cam_key].get_data()[:, :, :3], dtype=np.uint8)
                views[cam_key] = self.compositor.calibrate_wrist(
                    cam_key, raw_w, target_wh=(self.cfg.img_width, self.cfg.img_height)
                )
        return views

    def close(self) -> None:
        if self._sim_app is not None:
            self._sim_app.close()
            self._sim_app = None
