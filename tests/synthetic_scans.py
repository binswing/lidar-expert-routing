"""Synthetic LiDAR scans in the KITTI file layout, for tests that need files on disk. No real data.

Imported as `import synthetic_scans`, never as `tests.synthetic_scans`: on molab another
installed package is also called `tests` and would be found first.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ROAD, BUILDING, VEGETATION, UNLABELED = 40, 50, 70, 0  # raw SemanticKITTI labels


def scan(rng: np.random.Generator, rows: int = 16, columns: int = 360) -> tuple[np.ndarray, np.ndarray]:
    """A small scan: laser rows sweeping flat ground and walls at random distances.

    Returns points, float32 (N, 4) = x, y, z, remission, and raw labels, uint32 (N,).
    """
    elevation = np.deg2rad(np.linspace(3, -25, rows))[:, None]
    azimuth = np.linspace(-np.pi, np.pi, columns, endpoint=False)[None, :]
    wall = np.repeat(rng.uniform(5, 60, columns // 30 + 1), 30)[None, :columns]   # horizontal distance to a wall
    ground = np.where(elevation < 0, 1.73 / np.maximum(np.sin(-elevation), 1e-6), np.inf)
    hits_wall = wall / np.cos(elevation) < ground
    r = np.minimum(ground, wall / np.cos(elevation)) + rng.normal(0, 0.02, hits_wall.shape)
    keep = (r < 120) & (rng.random(r.shape) > 0.1)
    xyz = np.stack([r * np.cos(elevation) * np.cos(azimuth), r * np.cos(elevation) * np.sin(azimuth),
                    r * np.sin(elevation) * np.ones_like(azimuth)], axis=-1)
    labels = np.where(hits_wall, np.where(xyz[..., 2] > 0.5, VEGETATION, BUILDING), ROAD)
    labels = np.where(rng.random(r.shape) < 0.03, UNLABELED, labels)
    points = np.concatenate([xyz[keep], rng.integers(0, 100, (int(keep.sum()), 1)) / 100], axis=1).astype(np.float32)
    return points, labels[keep].astype(np.uint32)


def write_tree(root: Path, frames: dict[int, list[int]], seed: int = 0, **scan_args) -> dict[tuple[int, int], int]:
    """Write <root>/dataset/sequences/SS/velodyne|labels files. Returns the point count of every frame."""
    rng = np.random.default_rng(seed)
    counts = {}
    for sequence, frame_numbers in frames.items():
        folder = Path(root) / "dataset" / "sequences" / f"{sequence:02d}"
        (folder / "velodyne").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        for frame in frame_numbers:
            points, labels = scan(rng, **scan_args)
            points.tofile(folder / "velodyne" / f"{frame:06d}.bin")
            labels.tofile(folder / "labels" / f"{frame:06d}.label")
            counts[(sequence, frame)] = len(points)
    return counts
