"""The sparser sensor of RQ5: half of the 64 rows of CENet's range image removed (docs/PLAN.md §10, §16 of 9 Dec).

A point's row is the one upstream CENet's projection (common/laserscan.py) gives it: 64 rows over the pitch range
+3 to -25 degrees, computed in float32,

    row = clip(floor(64 * (1 - (pitch + 25 deg) / 28 deg)), 0, 63),   pitch = arcsin(z / |xyz|).

scripts/probe_rows.py checked on router_dev that these rows equal upstream's at every point compared. RQ5 keeps the
points in the even rows and removes those in the odd rows (fixed before RQ5 ran). A sparse scan is the kept points of
its full scan, with their labels, in their original order, written in the KITTI layout, so every script reads it like
any other scan. Needs no torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FOV_UP, FOV_DOWN, ROWS = 3.0, -25.0, 64   # CENet's sensor settings (its arch configs)


def rows_of(xyz: np.ndarray) -> np.ndarray:
    """The range-image row of every point, as upstream's LaserScan.do_range_projection computes it (float32)."""
    xyz = np.asarray(xyz, dtype=np.float32)
    fov_up, fov_down = FOV_UP / 180.0 * np.pi, FOV_DOWN / 180.0 * np.pi
    fov = abs(fov_down) + abs(fov_up)
    depth = np.linalg.norm(xyz, 2, axis=1)
    pitch = np.arcsin(xyz[:, 2] / depth)
    proj_y = (1.0 - (pitch + abs(fov_down)) / fov) * ROWS
    return np.maximum(0, np.minimum(ROWS - 1, np.floor(proj_y))).astype(np.int64)


def kept(xyz: np.ndarray) -> np.ndarray:
    """(N,) True for the points the sparser sensor keeps: those in the even rows."""
    return rows_of(xyz) % 2 == 0


def paths(data_root: Path, sequence: int, frame: int) -> tuple[Path, Path]:
    """The scan (.bin) and label (.label) files of a frame in the KITTI layout under <data_root>/dataset."""
    folder = Path(data_root) / "dataset" / "sequences" / f"{sequence:02d}"
    return folder / "velodyne" / f"{frame:06d}.bin", folder / "labels" / f"{frame:06d}.label"


def read(data_root: Path, sequence: int, frame: int) -> tuple[np.ndarray, np.ndarray]:
    """(points float32 (N, 4), raw labels uint32 (N,)) of a frame. Raises if they do not describe the same points."""
    scan, label = paths(data_root, sequence, frame)
    points = np.fromfile(scan, dtype="<f4").reshape(-1, 4)
    labels = np.fromfile(label, dtype="<u4")
    if len(points) != len(labels):
        raise ValueError(f"{scan}: {len(points)} points but {len(labels)} labels")
    return points, labels


def _copy(sparse_root: Path, sequence: int, frame: int) -> tuple[np.ndarray, np.ndarray] | None:
    """The sparse copy's (points, labels), or None if it is missing or its two files do not fit together."""
    scan, label = paths(sparse_root, sequence, frame)
    if not (scan.exists() and label.exists()):
        return None
    try:
        return read(sparse_root, sequence, frame)
    except ValueError:      # a damaged copy: a scan file that is no whole number of points, or a count that differs
        return None


def write(full_root: Path, sparse_root: Path, sequence: int, frame: int) -> tuple[int, int]:
    """Write the sparse copy of a frame; (points in the full scan, points kept). An existing copy that is exactly the
    kept points of the full scan is left as it is; any other copy is written again."""
    points, labels = read(full_root, sequence, frame)
    mask = kept(points[:, :3])
    scan, label = paths(sparse_root, sequence, frame)
    old = _copy(sparse_root, sequence, frame)
    if old is not None and np.array_equal(old[0], points[mask]) and np.array_equal(old[1], labels[mask]):
        return len(points), int(mask.sum())
    scan.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    points[mask].tofile(scan)
    labels[mask].tofile(label)
    return len(points), int(mask.sum())


def matches(full_root: Path, sparse_root: Path, sequence: int, frame: int) -> bool:
    """True if the sparse copy of a frame holds exactly the kept points of its full scan, with their labels."""
    points, labels = read(full_root, sequence, frame)
    mask = kept(points[:, :3])
    copy = _copy(sparse_root, sequence, frame)
    return copy is not None and np.array_equal(copy[0], points[mask]) and np.array_equal(copy[1], labels[mask])
