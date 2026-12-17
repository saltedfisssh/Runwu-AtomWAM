"""Offline RoboDojo / XPolicyLab HDF5 data processor for Runwu-AtomWAM."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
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

from .codecs import clean_text
from .history import RAW_FPS

CAMERA_ALIASES: tuple[tuple[str, ...], ...] = (
    ("cam_head", "cam_high", "head_camera"),
    ("cam_left_wrist", "cam_hand_left", "left_camera"),
    ("cam_right_wrist", "cam_hand_right", "right_camera"),
)
COLOR_FIELD_ALIASES: tuple[str, ...] = ("colors", "color", "rgb")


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

    for task_name, hdf5_path in ep_pairs:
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

            # Decode first head frame strictly via XPolicyLab decode_image_bit to validate codec & shape.
            head_rgb = np.asarray(decode_image_bit(fh[cam_keys[0]][0]), dtype=np.uint8)
            if head_rgb.ndim != 3 or head_rgb.shape[2] != 3:
                raise ValueError(f"Decoded head frame has invalid shape {head_rgb.shape} in {hdf5_path}")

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

        episodes.append(
            {
                "path": str(hdf5_path.resolve()),
                "task": task_name,
                "instruction": instruction,
                "n_frames": n_frames,
                "offset": offset,
                "fps": fps,
                "cameras": cam_keys,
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
    p = argparse.ArgumentParser(
        description="Process RoboDojo / XPolicyLab HDF5 trajectories for Runwu-AtomWAM training."
    )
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
