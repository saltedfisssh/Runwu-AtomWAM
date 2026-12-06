"""Offline RoboDojo / XPolicyLab HDF5 data processor for Runwu-AtomWAM WAM post-training.

Reads standard XPolicyLab HDF5 trajectory files using `XPolicyLab.utils.process_data`
(`get_robot_action_dim_info`, `pack_robot_state`, `decode_image_bit`) and generates:
  - `dataset_stats.json`: global z-score / min-max / quantile stats for 14-DoF joint actions & states
  - `wam_index.pt`: episode metadata, trajectories, optional subtask/2D anchor events, and window index

Trajectories containing only a global `instruction` (without subtask or 2D anchor annotations)
gracefully fall back to task-only samples.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch

from XPolicyLab.utils.process_data import (
    decode_image_bit,
    get_robot_action_dim_info,
    pack_robot_state,
)

from .planner_protocol import (
    clean_text,
    normalize_subtask_key,
    sanitize_arm_with_handover,
)
from .wam_backbone import RAW_FPS

CAMERA_ALIASES: tuple[tuple[str, ...], ...] = (
    ("cam_head", "cam_high", "head_camera"),
    ("cam_left_wrist", "cam_hand_left", "left_camera"),
    ("cam_right_wrist", "cam_hand_right", "right_camera"),
)
COLOR_FIELD_ALIASES: tuple[str, ...] = ("colors", "color", "rgb")

_USD_TO_CV_FLIP = np.diag([1.0, -1.0, -1.0]).astype(np.float64)
_MIN_DEPTH_M = 0.05


def _decode_hdf5_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return clean_text(value.decode("utf-8", "replace"))
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _decode_hdf5_text(value.item())
        return _decode_hdf5_text(value.tobytes())
    return clean_text(str(value).strip("\x00"))


def _resolve_camera_dataset_key(h5_file: h5py.File, aliases: tuple[str, ...]) -> str | None:
    if "vision" not in h5_file or not isinstance(h5_file["vision"], h5py.Group):
        return None
    vision = h5_file["vision"]
    for cam in aliases:
        if cam not in vision:
            continue
        node = vision[cam]
        if isinstance(node, h5py.Dataset):
            return f"vision/{cam}"
        if isinstance(node, h5py.Group):
            for field in COLOR_FIELD_ALIASES:
                if field in node and isinstance(node[field], h5py.Dataset):
                    return f"vision/{cam}/{field}"
    return None


def _read_group_arrays(group: h5py.Group) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key, obj in group.items():
        if isinstance(obj, h5py.Dataset):
            out[key] = np.asarray(obj[()])
    return out


def _normalize_uv(val: Any, width: int, height: int) -> tuple[list[int], bool]:
    if val is None or not isinstance(val, (list, tuple, np.ndarray)) or len(val) < 2:
        return [0, 0], False
    u, v = float(val[0]), float(val[1])
    if not (math.isfinite(u) and math.isfinite(v)):
        return [0, 0], False
    if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0 and (u != 0.0 or v != 0.0):
        u *= 999.0
        v *= 999.0
    elif u > 999.0 or v > 999.0:
        u = u * 999.0 / max(float(width - 1), 1.0)
        v = v * 999.0 / max(float(height - 1), 1.0)
    if u < 0.0 or u > 999.0 or v < 0.0 or v > 999.0:
        return [0, 0], False
    return [int(round(u)), int(round(v))], True


def _normalize_bbox(val: Any, width: int, height: int) -> tuple[list[int] | None, list[int], bool]:
    if val is None or not isinstance(val, (list, tuple, np.ndarray)) or len(val) < 4:
        return None, [0, 0], False
    coords = [float(val[i]) for i in range(4)]
    if not all(math.isfinite(c) for c in coords):
        return None, [0, 0], False
    x0, y0, x1, y1 = coords
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.0:
        x0, x1 = x0 * 999.0, x1 * 999.0
        y0, y1 = y0 * 999.0, y1 * 999.0
    elif max(x0, x1) > 999.0 or max(y0, y1) > 999.0:
        sx = 999.0 / max(float(width - 1), 1.0)
        sy = 999.0 / max(float(height - 1), 1.0)
        x0, x1 = x0 * sx, x1 * sx
        y0, y1 = y0 * sy, y1 * sy
    xa, xb = max(0.0, min(999.0, min(x0, x1))), max(0.0, min(999.0, max(x0, x1)))
    ya, yb = max(0.0, min(999.0, min(y0, y1))), max(0.0, min(999.0, max(y0, y1)))
    bbox = [int(round(xa)), int(round(ya)), int(round(xb)), int(round(yb))]
    center = [int(round(0.5 * (xa + xb))), int(round(0.5 * (ya + yb)))]
    return bbox, center, True


def _project_xyz_to_uv(
    xyz: Any,
    intrinsic: np.ndarray | None,
    extrinsic_usd: np.ndarray | None,
    width: int,
    height: int,
) -> tuple[list[int], bool]:
    if xyz is None or intrinsic is None or extrinsic_usd is None:
        return [0, 0], False
    pt = np.asarray(xyz, dtype=np.float64).reshape(-1)
    if pt.size < 3 or not np.isfinite(pt[:3]).all():
        return [0, 0], False
    if intrinsic.shape != (3, 3) or extrinsic_usd.shape != (4, 4):
        return [0, 0], False
    rot_cv = extrinsic_usd[:3, :3] @ _USD_TO_CV_FLIP
    cam_pos = extrinsic_usd[:3, 3]
    p_cv = rot_cv.T @ (pt[:3] - cam_pos)
    zc = float(p_cv[2])
    if not math.isfinite(zc) or zc <= _MIN_DEPTH_M:
        return [0, 0], False
    x_px = float(intrinsic[0, 0] * (p_cv[0] / zc) + intrinsic[0, 2])
    y_px = float(intrinsic[1, 1] * (p_cv[1] / zc) + intrinsic[1, 2])
    if x_px < -0.5 or x_px > (width - 0.5) or y_px < -0.5 or y_px > (height - 0.5):
        return [0, 0], False
    u = int(round(max(0.0, min(999.0, x_px * 999.0 / max(float(width - 1), 1.0)))))
    v = int(round(max(0.0, min(999.0, y_px * 999.0 / max(float(height - 1), 1.0)))))
    return [u, v], True


def _read_optional_camera_matrices(h5_file: h5py.File, head_key: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    parts = head_key.split("/")
    if len(parts) < 2:
        return None, None
    cam_group_path = "/".join(parts[:2])
    if cam_group_path not in h5_file or not isinstance(h5_file[cam_group_path], h5py.Group):
        return None, None
    grp = h5_file[cam_group_path]
    intrinsic = None
    extrinsic = None
    if "intrinsic_matrix" in grp:
        arr = np.asarray(grp["intrinsic_matrix"][()], dtype=np.float64)
        intrinsic = arr[0] if arr.ndim == 3 else arr
    if "extrinsic_matrix" in grp:
        arr = np.asarray(grp["extrinsic_matrix"][()], dtype=np.float64)
        extrinsic = arr[0] if arr.ndim == 3 else arr
    return intrinsic, extrinsic


def _read_raw_subtasks_json(h5_file: h5py.File) -> list[dict[str, Any]] | None:
    raw_json = ""
    for cand in ("additional_info/subtasks", "subtasks", "meta/subtasks"):
        if cand in h5_file and isinstance(h5_file[cand], h5py.Dataset):
            raw_json = _decode_hdf5_text(h5_file[cand][()])
            if raw_json:
                break
    if not raw_json:
        for attr_key in ("subtasks", "subtasks_json", "planner_meta"):
            if attr_key in h5_file.attrs:
                raw_json = _decode_hdf5_text(h5_file.attrs[attr_key])
                if raw_json:
                    break
    if not raw_json:
        return None
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    items = parsed.get("subtasks", parsed) if isinstance(parsed, dict) else parsed
    if not isinstance(items, list):
        return None
    return [x for x in items if isinstance(x, dict)]


def _extract_events_from_subtasks(
    raw_subtasks: list[dict[str, Any]] | None,
    *,
    instruction: str,
    n_frames: int,
    intrinsic: np.ndarray | None,
    extrinsic: np.ndarray | None,
    width: int,
    height: int,
) -> tuple[list[dict[str, Any]], bool]:
    if not raw_subtasks:
        return [], False

    inst_norm = normalize_subtask_key(instruction)
    events: list[dict[str, Any]] = []
    for item in raw_subtasks:
        start_val = item.get("start_frame", item.get("start"))
        end_val = item.get("end_frame", item.get("end"))
        if start_val is None or end_val is None:
            continue
        start_f = max(0, min(n_frames, int(start_val)))
        end_f = max(0, min(n_frames, int(end_val)))
        if end_f <= start_f:
            continue
        sub_text = clean_text(item.get("text") or item.get("subtask") or item.get("instruction") or "")
        if not sub_text:
            sub_text = instruction
        is_whole = normalize_subtask_key(sub_text) == inst_norm
        arm = sanitize_arm_with_handover(item.get("arm", "unknown"), sub_text)

        target_bbox, bbox_t_uv, has_t_bbox = _normalize_bbox(
            item.get("target_bbox", item.get("obj_bbox", item.get("bbox"))), width, height
        )
        place_bbox, bbox_p_uv, has_p_bbox = _normalize_bbox(item.get("place_bbox"), width, height)

        t_uv, m_t = _normalize_uv(
            item.get("target_uv", item.get("target_2d", item.get("obj_uv"))), width, height
        )
        if not m_t and has_t_bbox:
            t_uv, m_t = bbox_t_uv, True
        if not m_t:
            xyz = item.get("target_xyz", item.get("obj_xyz"))
            if xyz is None and isinstance(item.get("grasp_target"), dict):
                xyz = item["grasp_target"].get("obj_xyz") or item["grasp_target"].get("xyz")
            t_uv, m_t = _project_xyz_to_uv(xyz, intrinsic, extrinsic, width, height)

        p_uv, m_p = _normalize_uv(item.get("place_uv", item.get("place_2d")), width, height)
        if not m_p and has_p_bbox:
            p_uv, m_p = bbox_p_uv, True
        if not m_p:
            xyz = item.get("place_xyz")
            if xyz is None and isinstance(item.get("place_target"), dict):
                xyz = item["place_target"].get("xyz") or item["place_target"].get("pos")
            p_uv, m_p = _project_xyz_to_uv(xyz, intrinsic, extrinsic, width, height)

        ev: dict[str, Any] = {
            "start_frame": start_f,
            "end_frame": end_f,
            "subtask": sub_text,
            "subtask_is_task": bool(is_whole),
            "arm": arm,
            "target_uv": t_uv,
            "m_target": bool(m_t),
            "place_uv": p_uv,
            "m_place": bool(m_p),
        }
        if target_bbox is not None:
            ev["target_bbox"] = target_bbox
        if place_bbox is not None:
            ev["place_bbox"] = place_bbox
        if isinstance(item.get("observed_entries"), list) and item["observed_entries"]:
            ev["observed_entries"] = item["observed_entries"]
        events.append(ev)

    events.sort(key=lambda e: (e["start_frame"], e["end_frame"]))
    has_decomposed = any((not e["subtask_is_task"]) or e["m_target"] or e["m_place"] for e in events)
    return events, has_decomposed


def lookup_episode_event(ep: dict[str, Any], t: int) -> dict[str, Any]:
    """Return the active subtask / 2D anchor record for frame `t`, or task-only defaults."""
    instruction = clean_text(ep.get("instruction", ""))
    default = {
        "subtask": instruction,
        "subtask_is_task": True,
        "arm": "unknown",
        "target_uv": [0, 0],
        "m_target": False,
        "place_uv": [0, 0],
        "m_place": False,
    }
    events = ep.get("events") or ()
    if not events:
        return default
    lo, hi = 0, len(events) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        ev = events[mid]
        if t < int(ev["start_frame"]):
            hi = mid - 1
        elif t >= int(ev["end_frame"]):
            lo = mid + 1
        else:
            return ev
    return default


def discover_hdf5_episodes(
    *,
    input_dir: Path | None = None,
    raw_root: Path | None = None,
    bench_name: str | None = None,
    env_cfg_type: str = "arx_x5",
    tasks: Sequence[str] | None = None,
) -> list[tuple[str, Path]]:
    """Discover `(task_name, hdf5_path)` pairs from either `--input-dir` or `<raw_root>/<bench>/<task>/<env>/data/`."""
    discovered: list[tuple[str, Path]] = []

    if input_dir is not None:
        root = Path(input_dir).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Input directory not found: {root}")
        direct_files = sorted(root.glob("*.hdf5"))
        if direct_files:
            task_name = root.parent.parent.name if root.name == "data" and root.parent.name == env_cfg_type else root.name
            for p in direct_files:
                discovered.append((task_name, p))
            return discovered
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            task_name = child.name
            if tasks and task_name not in tasks:
                continue
            cand_dirs = [child / env_cfg_type / "data", child / "data", child]
            found_in_child = False
            for d in cand_dirs:
                if d.is_dir():
                    files = sorted(d.glob("*.hdf5"))
                    if files:
                        for p in files:
                            discovered.append((task_name, p))
                        found_in_child = True
                        break
            if not found_in_child:
                for p in sorted(child.rglob("*.hdf5")):
                    discovered.append((task_name, p))
        if not discovered:
            for p in sorted(root.rglob("*.hdf5")):
                discovered.append((p.parent.name, p))
        return discovered

    if raw_root is None or not bench_name:
        raise ValueError("Provide either --input-dir or both --raw-root and --bench-name")
    bench_dir = Path(raw_root).expanduser().resolve() / bench_name
    if not bench_dir.is_dir():
        raise FileNotFoundError(f"Benchmark data directory not found: {bench_dir}")
    task_names = list(tasks) if tasks else sorted(p.name for p in bench_dir.iterdir() if p.is_dir())
    for task_name in task_names:
        data_dir = bench_dir / task_name / env_cfg_type / "data"
        if not data_dir.is_dir():
            continue
        for p in sorted(data_dir.glob("*.hdf5")):
            discovered.append((task_name, p))
    return discovered


def _compute_field_stats(array: np.ndarray) -> dict[str, list[float]]:
    arr = np.asarray(array, dtype=np.float64)
    return {
        "global_mean": np.mean(arr, axis=0).tolist(),
        "global_std": np.std(arr, axis=0).tolist(),
        "global_min": np.min(arr, axis=0).tolist(),
        "global_max": np.max(arr, axis=0).tolist(),
        "global_q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "global_q99": np.quantile(arr, 0.99, axis=0).tolist(),
    }


def process_dataset(
    *,
    output_dir: Path,
    env_cfg_type: str = "arx_x5",
    action_type: str = "joint",
    input_dir: Path | None = None,
    raw_root: Path | None = None,
    bench_name: str | None = None,
    tasks: Sequence[str] | None = None,
    limit: int = 0,
    window_stride: int = 1,
) -> dict[str, Any]:
    if action_type != "joint":
        raise ValueError(f"Runwu-AtomWAM supports action_type='joint' only, got {action_type!r}")
    if window_stride <= 0:
        raise ValueError(f"window_stride must be positive, got {window_stride}")

    robot_info = get_robot_action_dim_info(env_cfg_type)
    expected_dim = sum(robot_info["arm_dim"]) + sum(robot_info["ee_dim"])
    ep_pairs = discover_hdf5_episodes(
        input_dir=input_dir,
        raw_root=raw_root,
        bench_name=bench_name,
        env_cfg_type=env_cfg_type,
        tasks=tasks,
    )
    if limit > 0:
        ep_pairs = ep_pairs[: int(limit)]
    if not ep_pairs:
        raise FileNotFoundError("No HDF5 trajectories discovered from the provided data source")

    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes: list[dict[str, Any]] = []
    states_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    states_stats_chunks: list[np.ndarray] = []
    actions_stats_chunks: list[np.ndarray] = []
    window_blocks: list[np.ndarray] = []
    offset = 0

    for ep_idx, (task_name, hdf5_path) in enumerate(ep_pairs):
        with h5py.File(hdf5_path, "r") as fh:
            if "state" not in fh or not isinstance(fh["state"], h5py.Group):
                raise KeyError(f"Missing 'state' group in {hdf5_path}")
            state_dict = _read_group_arrays(fh["state"])
            packed_states = np.asarray(
                pack_robot_state({"state": state_dict}, action_type, robot_info, source_type="dataset"),
                dtype=np.float32,
            )
            if packed_states.ndim != 2 or packed_states.shape[1] != expected_dim:
                raise ValueError(
                    f"Unexpected state shape {packed_states.shape} in {hdf5_path} (expected [T, {expected_dim}])"
                )
            n_frames = int(packed_states.shape[0])
            if n_frames < 2:
                continue

            has_explicit_action = False
            if "action" in fh and isinstance(fh["action"], h5py.Group):
                act_dict = _read_group_arrays(fh["action"])
                try:
                    packed_actions = np.asarray(
                        pack_robot_state(
                            {"action": act_dict},
                            action_type,
                            robot_info,
                            source_type="dataset",
                            state_type="action",
                        ),
                        dtype=np.float32,
                    )
                    if packed_actions.shape == packed_states.shape:
                        has_explicit_action = True
                except (KeyError, ValueError):
                    has_explicit_action = False

            if not has_explicit_action:
                # Standard RoboDojo contract: action[t] == state[t + 1]
                packed_actions = np.concatenate([packed_states[1:], packed_states[-1:]], axis=0)

            cam_keys: list[str] = []
            for aliases in CAMERA_ALIASES:
                key = _resolve_camera_dataset_key(fh, aliases)
                if key is None:
                    raise KeyError(f"Camera aliases {aliases} missing in {hdf5_path}")
                if len(fh[key]) < n_frames:
                    raise ValueError(f"Camera {key} has {len(fh[key])} frames < state frames {n_frames} in {hdf5_path}")
                cam_keys.append(key)

            # Decode first head frame strictly via XPolicyLab decode_image_bit to validate codec & get resolution.
            head_rgb = np.asarray(decode_image_bit(fh[cam_keys[0]][0]), dtype=np.uint8)
            if head_rgb.ndim != 3 or head_rgb.shape[2] != 3:
                raise ValueError(f"Decoded head frame has invalid shape {head_rgb.shape} in {hdf5_path}")
            img_h, img_w = int(head_rgb.shape[0]), int(head_rgb.shape[1])

            instruction = ""
            for key in ("instruction", "instructions", "task_instruction"):
                if key in fh and isinstance(fh[key], h5py.Dataset):
                    instruction = _decode_hdf5_text(fh[key][()])
                    if instruction:
                        break
            if not instruction:
                for key in ("instruction", "task_instruction"):
                    if key in fh.attrs:
                        instruction = _decode_hdf5_text(fh.attrs[key])
                        if instruction:
                            break
            if not instruction:
                instruction = task_name.replace("_", " ")

            fps = RAW_FPS
            if "additional_info/frequency" in fh:
                try:
                    fps = float(np.asarray(fh["additional_info/frequency"][()]).item())
                except Exception:
                    fps = RAW_FPS

            intrinsic, extrinsic = _read_optional_camera_matrices(fh, cam_keys[0])
            raw_subtasks = _read_raw_subtasks_json(fh)
            events, has_subtasks = _extract_events_from_subtasks(
                raw_subtasks,
                instruction=instruction,
                n_frames=n_frames,
                intrinsic=intrinsic,
                extrinsic=extrinsic,
                width=img_w,
                height=img_h,
            )

        episodes.append(
            {
                "path": str(hdf5_path.resolve()),
                "task": task_name,
                "instruction": instruction,
                "n_frames": n_frames,
                "offset": offset,
                "fps": fps,
                "cameras": cam_keys,
                "has_subtasks": bool(has_subtasks),
                "events": events,
            }
        )
        states_list.append(packed_states)
        actions_list.append(packed_actions)
        if has_explicit_action:
            states_stats_chunks.append(packed_states)
            actions_stats_chunks.append(packed_actions)
        else:
            states_stats_chunks.append(packed_states[:-1])
            actions_stats_chunks.append(packed_states[1:])

        starts = np.arange(0, n_frames - 1, int(window_stride), dtype=np.int64)
        if starts.size:
            window_blocks.append(
                np.stack([np.full(starts.size, len(episodes) - 1, dtype=np.int64), starts], axis=1)
            )
        offset += n_frames

    if not episodes:
        raise RuntimeError("No valid trajectories (>= 2 frames) remained after scanning input files")

    all_states = np.concatenate(states_list, axis=0)
    all_actions = np.concatenate(actions_list, axis=0)
    windows = np.concatenate(window_blocks, axis=0) if window_blocks else np.empty((0, 2), dtype=np.int64)

    stats = {
        "action": {"default": _compute_field_stats(np.concatenate(actions_stats_chunks, axis=0))},
        "state": {"default": _compute_field_stats(np.concatenate(states_stats_chunks, axis=0))},
    }
    stats_path = out_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    wam_index = {
        "schema_version": "runwu_atomwam.wam_index.v1",
        "env_cfg_type": env_cfg_type,
        "action_type": action_type,
        "action_dim": int(expected_dim),
        "fps": float(RAW_FPS),
        "episodes": episodes,
        "states": torch.from_numpy(all_states).to(torch.float32),
        "actions": torch.from_numpy(all_actions).to(torch.float32),
        "windows": torch.from_numpy(windows).to(torch.int64),
    }
    index_path = out_dir / "wam_index.pt"
    torch.save(wam_index, index_path)

    manifest = {
        "schema_version": "runwu_atomwam.data_processing.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "env_cfg_type": env_cfg_type,
        "action_type": action_type,
        "action_dim": int(expected_dim),
        "num_episodes": len(episodes),
        "num_episodes_with_subtasks": sum(1 for ep in episodes if ep["has_subtasks"]),
        "num_frames": int(all_states.shape[0]),
        "num_wam_windows": int(windows.shape[0]),
        "tasks": sorted({ep["task"] for ep in episodes}),
        "outputs": {
            "dataset_stats": stats_path.name,
            "wam_index": index_path.name,
        },
    }
    (out_dir / "processing_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Process RoboDojo / XPolicyLab HDF5 trajectories for Runwu-AtomWAM WAM post-training.")
    p.add_argument("--input-dir", type=Path, default=None, help="Directory with HDF5 episodes or <task>/<env>/data/*.hdf5")
    p.add_argument("--raw-root", type=Path, default=None, help="Raw data root containing <bench>/<task>/<env>/data/*.hdf5")
    p.add_argument("--bench-name", type=str, default=None, help="Benchmark subdirectory name under --raw-root")
    p.add_argument("--tasks", type=str, default="", help="Optional comma-separated task names to include")
    p.add_argument("--env-cfg-type", type=str, default="arx_x5")
    p.add_argument("--action-type", type=str, default="joint")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0, help="Optional maximum number of episodes (0 = all)")
    p.add_argument("--window-stride", type=int, default=1, help="WAM start-frame stride per episode")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()] if args.tasks else None
    manifest = process_dataset(
        output_dir=args.output_dir,
        env_cfg_type=args.env_cfg_type,
        action_type=args.action_type,
        input_dir=args.input_dir,
        raw_root=args.raw_root,
        bench_name=args.bench_name,
        tasks=task_list,
        limit=args.limit,
        window_stride=args.window_stride,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
