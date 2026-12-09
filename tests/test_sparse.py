"""The sparser sensor of RQ5 (protocol/sparse.py): which points it keeps, and the sparse copy of a scan. Made-up data."""
from __future__ import annotations

import numpy as np
import pytest

import synthetic_scans as synthetic
from protocol import sparse


def at_pitch(degrees, distance: float = 10.0) -> np.ndarray:
    pitch = np.radians(np.asarray(degrees, dtype=np.float64))
    return np.stack([distance * np.cos(pitch), np.zeros_like(pitch), distance * np.sin(pitch)], axis=1)


def test_the_points_in_the_even_rows_are_kept():
    width = 28.0 / 64
    centres = [3.0 - (r + 0.5) * width for r in range(64)]
    assert sparse.kept(at_pitch(centres)).tolist() == [r % 2 == 0 for r in range(64)]
    assert sparse.kept(at_pitch([10.0, -40.0])).tolist() == [True, False]   # above the view: row 0; below: row 63


def test_a_sparse_copy_is_the_kept_points_with_their_labels_in_their_order(tmp_path):
    synthetic.write_tree(tmp_path / "full", {8: [0, 1]})
    points, labels = sparse.read(tmp_path / "full", 8, 0)
    total, kept = sparse.write(tmp_path / "full", tmp_path / "sparse", 8, 0)
    mask = sparse.kept(points[:, :3])
    assert (total, kept) == (len(points), int(mask.sum())) and 0 < kept < total
    copy_points, copy_labels = sparse.read(tmp_path / "sparse", 8, 0)
    assert np.array_equal(copy_points, points[mask]) and np.array_equal(copy_labels, labels[mask])
    assert sparse.matches(tmp_path / "full", tmp_path / "sparse", 8, 0)
    scan, _ = sparse.paths(tmp_path / "sparse", 8, 0)
    written = scan.stat().st_mtime_ns
    assert sparse.write(tmp_path / "full", tmp_path / "sparse", 8, 0) == (total, kept) and scan.stat().st_mtime_ns == written
    copy_points[:-1].tofile(scan)                       # a copy that lost a point: found, and written again
    assert not sparse.matches(tmp_path / "full", tmp_path / "sparse", 8, 0)
    with pytest.raises(ValueError, match="points but"):
        sparse.read(tmp_path / "sparse", 8, 0)
    sparse.write(tmp_path / "full", tmp_path / "sparse", 8, 0)
    assert sparse.matches(tmp_path / "full", tmp_path / "sparse", 8, 0)
