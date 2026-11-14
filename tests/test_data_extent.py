"""scripts/data_extent.py: the counts behind the clip-box check (docs/PLAN.md §5.1 item 2)."""
from __future__ import annotations

import numpy as np

from experts import spunet
from scripts import data_extent

EDGES = [0.0, 10.0, 20.0, 30.0, 40.0, float("inf")]


def shard(points_m, labels, offsets, frames, sequence=6):
    return {"xyz": np.round(np.array(points_m) * 100).astype(np.int16), "label": np.array(labels, dtype=np.uint8),
            "offsets": np.array(offsets), "frames": np.array(frames), "sequence": np.array(sequence)}


def test_counts_of_a_hand_made_shard():
    stats = data_extent.shard_stats(shard(
        [(10, 0, 0),       # labelled, inside every box, 10 m away: range bin 10-20
         (40, 0, 0),       # labelled, beyond 35.2 m in x: upstream moves it; range bin 40+
         (0, 0, -5),       # labelled, below z = -4: upstream moves it; range bin 0-10
         (60, 0, 0),       # unlabeled: not counted among the labelled points
         (0, 79, 1),       # labelled, beyond 35.2 m in y and farther than 50 m
         (3, 4, 0)],       # labelled, 5 m away
        labels=[1, 9, 9, 0, 13, 15], offsets=[0, 4, 6], frames=[7, 8]), EDGES)

    assert stats["all"]["points"] == 6 and stats["labelled"]["points"] == 5
    assert stats["all"]["max_m"] == [60.0, 79.0, 1.0] and stats["all"]["min_m"] == [0.0, 0.0, -5.0]
    assert stats["labelled"]["max_m"] == [40.0, 79.0, 1.0]
    assert stats["labelled_moved_by_upstream_box"] == 3 and stats["labelled_beyond_35_2_m_in_x_or_y"] == 2
    assert stats["all_moved_by_our_box"] == 0
    assert stats["labelled_per_range_bin"] == [2, 1, 0, 0, 2]          # a bin is [low, high), as in eval/metrics.py
    assert stats["labelled_beyond_50_m"] == 1
    assert stats["largest_frame"] == (79.0, 6, 8)                      # 79 m, in frame 8 of sequence 06

    merged = data_extent.merge([stats, stats])
    assert merged["labelled"]["points"] == 10 and merged["labelled_per_range_bin"] == [4, 2, 0, 0, 4]
    assert merged["largest_coordinate"] == {"metres": 79.0, "frame": "06/000008"}
    assert abs(merged["all"]["max_distance_m"] - np.sqrt(79.0**2 + 1)) < 1e-4   # distances are computed in float32


def test_outside_matches_what_clipping_would_change():
    rng = np.random.default_rng(0)
    xyz_cm = rng.integers(-6000, 6000, (5000, 3)).astype(np.int16)
    metres = xyz_cm / 100
    box = spunet.UPSTREAM_CLIP_BOX
    clipped = np.clip(metres, box[:3], box[3:])
    assert np.array_equal(data_extent.outside(xyz_cm, box), (clipped != metres).any(axis=1))
    assert not data_extent.outside(xyz_cm, spunet.CLIP_BOX).any()
