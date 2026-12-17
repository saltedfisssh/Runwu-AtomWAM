"""Extract a static median background plate and tabletop statistics from RoboDojo HDF5 demos."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image

from XPolicyLab.utils.process_data import decode_image_bit

from .scene_config import TabletopSceneConfig, load_scene_config


def collect_hdf5_episodes(input_dir: Path, max_episodes: int = 0) -> list[Path]:
    files = sorted(input_dir.rglob("*.hdf5"))
    if max_episodes > 0:
        files = files[: int(max_episodes)]
    return files


def extract_median_background(
    hdf5_paths: list[Path],
    *,
    camera_key: str = "vision/cam_head/colors",
    frames_per_episode: int = 4,
    scene_cfg: TabletopSceneConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute a pixelwise median static background plate from HDF5 frames decoded via `decode_image_bit`."""
    if not hdf5_paths:
        raise ValueError("No HDF5 files supplied for background extraction")
    cfg = scene_cfg if scene_cfg is not None else TabletopSceneConfig()
    samples: list[np.ndarray] = []
    for hp in hdf5_paths:
        with h5py.File(hp, "r") as f:
            if camera_key not in f:
                continue
            ds = f[camera_key]
            n = int(ds.shape[0])
            if n <= 0:
                continue
            idxs = np.linspace(0, max(0, n - 1), num=min(int(frames_per_episode), n), dtype=np.int64)
            for fi in np.unique(idxs):
                rgb = np.ascontiguousarray(np.asarray(decode_image_bit(ds[int(fi)]), dtype=np.uint8))
                samples.append(rgb)
    if not samples:
        raise RuntimeError(f"Could not decode any frames from camera key {camera_key!r}")

    stack = np.stack(samples, axis=0)
    median_rgb = np.median(stack, axis=0).round().clip(0, 255).astype(np.uint8)

    H, W = median_rgb.shape[:2]
    # Estimate central tabletop RGB median from lower-middle tabletop ROI
    roi = median_rgb[int(H * 0.45) : int(H * 0.85), int(W * 0.25) : int(W * 0.75)]
    table_rgb_med = [round(float(v), 2) for v in np.median(roi.reshape(-1, 3), axis=0)]
    meta = {
        "camera_key": camera_key,
        "num_episodes": len(hdf5_paths),
        "num_sampled_frames": len(samples),
        "image_shape": [int(H), int(W), 3],
        "table_rgb_median": table_rgb_med,
        "z_table": float(cfg.z_table),
    }
    return median_rgb, meta


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Extract static median tabletop/background plate from RoboDojo HDF5 demonstrations."
    )
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing *.hdf5 demonstration files")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for background PNG and metadata JSON")
    p.add_argument("--scene-config", type=Path, default=None, help="Optional TabletopSceneConfig JSON path")
    p.add_argument("--camera-key", type=str, default="vision/cam_head/colors", help="HDF5 dataset path for camera frames")
    p.add_argument("--max-episodes", type=int, default=32, help="Maximum number of episodes to sample (0 = all)")
    p.add_argument("--frames-per-episode", type=int, default=4, help="Evenly spaced frames sampled per episode")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    cfg = load_scene_config(args.scene_config) if args.scene_config is not None else TabletopSceneConfig()
    episodes = collect_hdf5_episodes(args.input_dir, max_episodes=args.max_episodes)
    if not episodes:
        raise FileNotFoundError(f"No *.hdf5 files found under {args.input_dir}")

    median_rgb, meta = extract_median_background(
        episodes,
        camera_key=args.camera_key,
        frames_per_episode=args.frames_per_episode,
        scene_cfg=cfg,
    )
    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bg_path = out_dir / "background_head_median.png"
    meta_path = out_dir / "background_meta.json"
    Image.fromarray(median_rgb, mode="RGB").save(bg_path)
    meta["background_image"] = bg_path.name
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[background_extract] Saved {bg_path} and {meta_path} ({meta['num_sampled_frames']} frames)")


if __name__ == "__main__":
    main()
