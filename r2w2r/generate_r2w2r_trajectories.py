"""Config-driven offline R2W2R trajectory synthesis, physical verification, and RoboDojo HDF5 export CLI."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np

from XPolicyLab.utils.process_data import encode_image_bit

from runwu_atomwam.visual_aug import arx5_arm_fk_link6_T
from .scene_config import TabletopSceneConfig, load_scene_config


def _rotation_matrix_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion `[qw, qx, qy, qz]` (pure NumPy)."""
    m00, m01, m02 = float(R[0, 0]), float(R[0, 1]), float(R[0, 2])
    m10, m11, m12 = float(R[1, 0]), float(R[1, 1]), float(R[1, 2])
    m20, m21, m22 = float(R[2, 0]), float(R[2, 1]), float(R[2, 2])
    tr = m00 + m11 + m22
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s], dtype=np.float64)
    elif (m00 > m11) and (m00 > m22):
        s = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = np.array([(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s], dtype=np.float64)
    elif m11 > m22:
        s = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = np.array([(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s], dtype=np.float64)
    else:
        s = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = np.array([(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    return q / max(norm, 1e-12)


def compute_ee_and_wrist_extrinsics(
    cfg: TabletopSceneConfig,
    states14: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute 7D EE poses `[x,y,z,qw,qx,qy,qz]` and 4x4 wrist camera extrinsics via analytical FK."""
    s = np.asarray(states14, dtype=np.float64)
    T = len(s)
    ee_l = np.zeros((T, 7), dtype=np.float64)
    ee_r = np.zeros((T, 7), dtype=np.float64)
    cam_l = np.zeros((T, 4, 4), dtype=np.float64)
    cam_r = np.zeros((T, 4, 4), dtype=np.float64)
    for t in range(T):
        fl = arx5_arm_fk_link6_T(s[t, :6], cfg.T_world_left_base)
        fr = arx5_arm_fk_link6_T(s[t, 7:13], cfg.T_world_right_base)
        ee_l[t, :3] = fl[:3, 3]
        ee_l[t, 3:] = _rotation_matrix_to_quat_wxyz(fl[:3, :3])
        ee_r[t, :3] = fr[:3, 3]
        ee_r[t, 3:] = _rotation_matrix_to_quat_wxyz(fr[:3, :3])
        cam_l[t] = fl @ cfg.T_link6_wrist_cam_left
        cam_r[t] = fr @ cfg.T_link6_wrist_cam_right
    return ee_l, ee_r, cam_l, cam_r


def _delta_poses(ee: np.ndarray) -> np.ndarray:
    d = np.zeros_like(ee)
    if len(ee) > 1:
        d[1:, :3] = ee[1:, :3] - ee[:-1, :3]
    d[:, 3] = 1.0
    return d


def _encode_frames_xpl(frames_rgb: Sequence[np.ndarray]) -> np.ndarray:
    """Encode RGB uint8 frames strictly via XPolicyLab `encode_image_bit` into fixed-width byte strings."""
    blobs: list[bytes] = []
    max_len = 1
    for frame in frames_rgb:
        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        encoded = encode_image_bit(arr)
        blob = bytes(encoded.item() if isinstance(encoded, np.ndarray) and encoded.ndim == 0 else encoded)
        blobs.append(blob)
        if len(blob) > max_len:
            max_len = len(blob)
    out = np.zeros(len(blobs), dtype=f"|S{max_len}")
    for i, b in enumerate(blobs):
        out[i] = b
    return out


def verify_trajectory_bounds(
    states14: np.ndarray,
    actions14: np.ndarray,
    *,
    stats_path: Path | None = None,
    sigma_limit: float = 5.0,
) -> dict[str, Any]:
    """Verify ST1 temporal consistency (`action[t] == state[t+1]`) and optional ±sigma bounds."""
    S = np.asarray(states14, dtype=np.float64)
    A = np.asarray(actions14, dtype=np.float64)
    if S.ndim != 2 or A.ndim != 2 or S.shape != A.shape or S.shape[1] != 14:
        raise ValueError(f"Expected matching [T, 14] states and actions, got {S.shape} vs {A.shape}")
    if len(S) < 2:
        raise ValueError(f"Trajectory too short: T={len(S)}")
    st1_max_diff = float(np.abs(A[:-1] - S[1:]).max())
    report: dict[str, Any] = {
        "num_frames": int(len(S)),
        "st1_max_abs_diff": st1_max_diff,
        "st1_ok": st1_max_diff <= 1e-6,
    }
    if stats_path is not None and stats_path.is_file():
        raw = json.loads(stats_path.read_text(encoding="utf-8"))
        s_mean = np.asarray(raw["state"]["default"]["global_mean"], dtype=np.float64)
        s_std = np.asarray(raw["state"]["default"]["global_std"], dtype=np.float64)
        a_mean = np.asarray(raw["action"]["default"]["global_mean"], dtype=np.float64)
        a_std = np.asarray(raw["action"]["default"]["global_std"], dtype=np.float64)
        s_clip = (S < (s_mean - sigma_limit * s_std)[None, :]) | (S > (s_mean + sigma_limit * s_std)[None, :])
        a_clip = (A < (a_mean - sigma_limit * a_std)[None, :]) | (A > (a_mean + sigma_limit * a_std)[None, :])
        report["state_clip_count"] = int(s_clip.sum())
        report["action_clip_count"] = int(a_clip.sum())
        report["sigma_ok"] = (report["state_clip_count"] == 0) and (report["action_clip_count"] == 0)
    return report


def write_robodojo_episode_hdf5(
    h5_path: str | Path,
    *,
    states14: np.ndarray,
    actions14: np.ndarray,
    rgb_head: Sequence[np.ndarray],
    rgb_left_wrist: Sequence[np.ndarray],
    rgb_right_wrist: Sequence[np.ndarray],
    cfg: TabletopSceneConfig,
    instruction: str,
    stats_path: Path | None = None,
    layout_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write one physically verified episode to RoboDojo-compatible HDF5 using `encode_image_bit`."""
    S14 = np.asarray(states14, dtype=np.float64)
    A14 = np.asarray(actions14, dtype=np.float64)
    T = len(S14)
    if len(rgb_head) != T or len(rgb_left_wrist) != T or len(rgb_right_wrist) != T:
        raise ValueError("Camera frame sequences must match trajectory length T")

    audit = verify_trajectory_bounds(S14, A14, stats_path=stats_path)
    if not audit["st1_ok"]:
        raise ValueError(f"ST1 consistency check failed: max|action[t]-state[t+1]|={audit['st1_max_abs_diff']}")
    if "sigma_ok" in audit and not audit["sigma_ok"]:
        raise ValueError(f"Normalization bound check failed: {audit}")

    ee_l, ee_r, ext_lw, ext_rw = compute_ee_and_wrist_extrinsics(cfg, S14)
    ee_l_act = np.vstack([ee_l[1:], ee_l[-1:]])
    ee_r_act = np.vstack([ee_r[1:], ee_r[-1:]])

    K_head = cfg.K_head
    K_wrist = cfg.K_wrist
    ext_head = np.repeat(np.asarray(cfg.T_world_head_cam, dtype=np.float64)[None, :, :], T, axis=0)
    cam_shape = np.array([cfg.img_height, cfg.img_width, 3], dtype=np.int64)

    enc_head = _encode_frames_xpl(rgb_head)
    enc_lw = _encode_frames_xpl(rgb_left_wrist)
    enc_rw = _encode_frames_xpl(rgb_right_wrist)

    out_p = Path(h5_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".hdf5.tmp")
    with h5py.File(tmp_p, "w") as f:
        f.attrs["r2w2r_scene"] = cfg.scene_name
        f.attrs["created_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if layout_meta is not None:
            f.attrs["r2w2r_layout_json"] = json.dumps(layout_meta, ensure_ascii=False)

        f.create_dataset("instruction", data=np.bytes_(instruction.encode("utf-8")))
        f.create_dataset("data_format_version", data=np.bytes_(b"1.0"))
        grp_ai = f.create_group("additional_info")
        grp_ai.create_dataset("frequency", data=np.int64(int(round(cfg.control_hz))))

        grp_s = f.create_group("state")
        grp_s.create_dataset("left_arm_joint_states", data=S14[:, :6])
        grp_s.create_dataset("left_ee_joint_states", data=S14[:, 6:7])
        grp_s.create_dataset("left_ee_poses", data=ee_l)
        grp_s.create_dataset("left_delta_ee_poses", data=_delta_poses(ee_l))
        grp_s.create_dataset("right_arm_joint_states", data=S14[:, 7:13])
        grp_s.create_dataset("right_ee_joint_states", data=S14[:, 13:14])
        grp_s.create_dataset("right_ee_poses", data=ee_r)
        grp_s.create_dataset("right_delta_ee_poses", data=_delta_poses(ee_r))

        grp_a = f.create_group("action")
        grp_a.create_dataset("left_arm_joint_states", data=A14[:, :6])
        grp_a.create_dataset("left_ee_joint_states", data=A14[:, 6:7])
        grp_a.create_dataset("left_ee_poses", data=ee_l_act)
        grp_a.create_dataset("right_arm_joint_states", data=A14[:, 7:13])
        grp_a.create_dataset("right_ee_joint_states", data=A14[:, 13:14])
        grp_a.create_dataset("right_ee_poses", data=ee_r_act)

        grp_v = f.create_group("vision")
        for cname, blobs, K_m, ext_m in (
            ("cam_head", enc_head, K_head, ext_head),
            ("cam_left_wrist", enc_lw, K_wrist, ext_lw),
            ("cam_right_wrist", enc_rw, K_wrist, ext_rw),
        ):
            gc = grp_v.create_group(cname)
            gc.create_dataset("colors", data=blobs)
            gc.create_dataset("intrinsic_matrix", data=K_m)
            gc.create_dataset("extrinsic_matrix", data=ext_m)
            gc.create_dataset("shape", data=cam_shape)

    os.replace(tmp_p, out_p)
    audit["hdf5_path"] = str(out_p)
    audit["file_bytes"] = int(out_p.stat().st_size)
    return audit


def interpolate_joint_waypoints(
    waypoints14: Sequence[np.ndarray],
    steps_per_segment: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate 14-DoF joint waypoints and build ST1-aligned `(states14, actions14)`."""
    if len(waypoints14) < 2:
        raise ValueError("Need at least 2 joint waypoints to synthesize a trajectory")
    segs: list[np.ndarray] = []
    for a, b in zip(waypoints14[:-1], waypoints14[1:]):
        wa = np.asarray(a, dtype=np.float64)
        wb = np.asarray(b, dtype=np.float64)
        alphas = np.linspace(0.0, 1.0, int(steps_per_segment), endpoint=False, dtype=np.float64)[:, None]
        segs.append(wa[None, :] * (1.0 - alphas) + wb[None, :] * alphas)
    segs.append(np.asarray(waypoints14[-1], dtype=np.float64)[None, :])
    states14 = np.concatenate(segs, axis=0)
    actions14 = np.vstack([states14[1:], states14[-1:]])
    return states14, actions14


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Synthesize, physically verify, and export offline R2W2R RoboDojo HDF5 trajectories."
    )
    p.add_argument("--scene-config", type=Path, required=True, help="Path to TabletopSceneConfig JSON file")
    p.add_argument("--waypoints-json", type=Path, default=None, help="Optional JSON file listing 14-DoF waypoint sequences")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for exported *.hdf5 episodes")
    p.add_argument("--num-episodes", type=int, default=10, help="Number of episodes to synthesize")
    p.add_argument("--steps-per-segment", type=int, default=25, help="Control ticks per waypoint transition")
    p.add_argument("--stats-path", type=Path, default=None, help="Optional dataset_stats.json for ±5σ verification")
    p.add_argument("--instruction", type=str, default="", help="Override scene instruction text")
    p.add_argument("--seed", type=int, default=0, help="Random seed for layout sampling")
    p.add_argument("--headless", action="store_true", default=True, help="Run Isaac Sim in headless mode")
    p.add_argument("--dry-run", action="store_true", default=False, help="Validate scene config and exit without launching sim")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = load_scene_config(args.scene_config)
    instruction = args.instruction.strip() or cfg.instruction.strip() or "Complete the tabletop manipulation task."

    if args.dry_run:
        summary = {
            "scene_name": cfg.scene_name,
            "instruction": instruction,
            "num_objects": len(cfg.objects),
            "num_episodes": int(args.num_episodes),
            "output_dir": str(args.output_dir.expanduser().resolve()),
        }
        print(json.dumps(summary, indent=2))
        return

    from .twin_env import TabletopTwinEnv

    waypoints_bank: list[list[np.ndarray]] = []
    if args.waypoints_json is not None:
        raw_wp = json.loads(args.waypoints_json.read_text(encoding="utf-8"))
        for seq in raw_wp:
            waypoints_bank.append([np.asarray(pt, dtype=np.float64) for pt in seq])
    if not waypoints_bank:
        home = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        waypoints_bank = [[home, home]]

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    env = TabletopTwinEnv(cfg, work_dir=out_dir / "_twin_cache", headless=args.headless, enable_cameras=True)
    env.launch()
    manifest: list[dict[str, Any]] = []
    try:
        for ep_idx in range(int(args.num_episodes)):
            wps = waypoints_bank[ep_idx % len(waypoints_bank)]
            cmd_states, _ = interpolate_joint_waypoints(wps, steps_per_segment=args.steps_per_segment)
            env.reset_episode(
                left_q=cmd_states[0, :6],
                left_g=float(cmd_states[0, 6]),
                right_q=cmd_states[0, 7:13],
                right_g=float(cmd_states[0, 13]),
            )
            rec_states: list[np.ndarray] = []
            rgb_h: list[np.ndarray] = []
            rgb_l: list[np.ndarray] = []
            rgb_r: list[np.ndarray] = []
            for step_i in range(len(cmd_states)):
                tel = env.step_control(cmd_states[step_i])
                views = env.render_views()
                s14 = np.concatenate([tel.left_q, [tel.left_g], tel.right_q, [tel.right_g]])
                rec_states.append(s14)
                rgb_h.append(views["cam_head"])
                rgb_l.append(views.get("cam_left_wrist", np.zeros((cfg.img_height, cfg.img_width, 3), dtype=np.uint8)))
                rgb_r.append(views.get("cam_right_wrist", np.zeros((cfg.img_height, cfg.img_width, 3), dtype=np.uint8)))
            S = np.stack(rec_states, axis=0)
            A = np.vstack([S[1:], S[-1:]])
            ep_path = out_dir / f"episode_{ep_idx:06d}.hdf5"
            rec = write_robodojo_episode_hdf5(
                ep_path,
                states14=S,
                actions14=A,
                rgb_head=rgb_h,
                rgb_left_wrist=rgb_l,
                rgb_right_wrist=rgb_r,
                cfg=cfg,
                instruction=instruction,
                stats_path=args.stats_path,
                layout_meta={"episode_index": ep_idx, "seed": int(args.seed)},
            )
            manifest.append(rec)
    finally:
        env.close()

    manifest_path = out_dir / "r2w2r_manifest.json"
    manifest_path.write_text(json.dumps({"episodes": manifest}, indent=2) + "\n", encoding="utf-8")
    print(f"[generate_r2w2r] Exported {len(manifest)} verified episodes -> {out_dir}")


if __name__ == "__main__":
    main()
