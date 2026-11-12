"""The class-count script on a hand-made label zip with known answers."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import yaml

from scripts.class_counts import count_labels

REPO = Path(__file__).resolve().parents[1]


def test_count_labels_on_a_known_example(tmp_path):
    classes = yaml.safe_load((REPO / "configs" / "semantickitti_classes.yaml").read_text(encoding="utf-8"))
    names = ["unlabeled"] + classes["class_names"]

    # raw labels; `x | (i << 16)` adds an instance id in the upper 16 bits, which must be ignored
    seq06_a = np.array([10, 10, 252, 40, 60, 0, 1, 81, 30 | (7 << 16)], dtype="<u4")
    seq06_b = np.array([40, 70, 70], dtype="<u4")
    seq09 = np.array([40, 40, 40, 99, 52, 255 | (3 << 16), 32], dtype="<u4")
    seq11 = np.array([10, 10], dtype="<u4")  # a sequence we did not ask for
    path = tmp_path / "labels.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("dataset/sequences/06/labels/000000.label", seq06_a.tobytes())
        zf.writestr("dataset/sequences/06/labels/000001.label", seq06_b.tobytes())
        zf.writestr("dataset/sequences/09/labels/000000.label", seq09.tobytes())
        zf.writestr("dataset/sequences/11/labels/000000.label", seq11.tobytes())
        zf.writestr("dataset/sequences/09/poses.txt", "not a label file")

    points, frames_with, raw_points, n_frames = count_labels(path, classes["learning_map"], [6, 9])

    def named(counts):
        return {names[i]: int(c) for i, c in enumerate(counts) if c}

    assert n_frames == {6: 2, 9: 1}
    # 10, 10 and moving-car 252 -> car; 40, lane-marking 60 and 40 -> road; 0 and outlier 1 -> unlabeled
    assert named(points[6]) == {"unlabeled": 2, "car": 3, "person": 1, "road": 3, "vegetation": 2, "traffic-sign": 1}
    assert named(frames_with[6]) == {"unlabeled": 1, "car": 1, "person": 1, "road": 2, "vegetation": 1, "traffic-sign": 1}
    # 99 and 52 -> unlabeled; moving-motorcyclist 255 and 32 -> motorcyclist
    assert named(points[9]) == {"unlabeled": 2, "motorcyclist": 2, "road": 3}
    assert int(raw_points[9][255]) == 1 and int(raw_points[6][30]) == 1
    assert sum(int(p.sum()) for p in points.values()) == len(seq06_a) + len(seq06_b) + len(seq09)
