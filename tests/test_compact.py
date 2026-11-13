"""The compact data format and the pack -> restore round trip (docs/PLAN.md §12)."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from protocol import compact, splits
from scripts import _common, pack_data, restore_data

RAW_LABELS = np.array([0, 1, 10, 11, 13, 15, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 52, 60, 70, 71, 72, 80, 81,
                       99, 252, 253, 254, 255, 256, 257, 258, 259], dtype=np.uint32)


def fake_scan(rng, n):
    """A random scan with KITTI-like value ranges, and labels that also carry instance ids."""
    points = np.empty((n, 4), dtype=np.float32)
    points[:, :3] = rng.uniform(-80, 80, (n, 3))
    points[:, 3] = rng.integers(0, 100, n) / 100  # KITTI remissions are multiples of 0.01
    labels = rng.choice(RAW_LABELS, n) | (rng.integers(0, 500, n).astype(np.uint32) << 16)
    return points, labels.astype(np.uint32)


# ---------------------------------------------------------------------------- labels

def test_label_tables_are_consistent_with_the_config():
    to_mapped, to_raw = compact.label_tables()
    assert np.array_equal(to_mapped[to_raw], np.arange(20))        # learning_map_inv is an inverse
    assert to_mapped[252] == 1 and to_mapped[60] == 9 and to_mapped[52] == 0
    assert to_mapped[2] == 255                                      # 2 is not a SemanticKITTI raw label


def test_map_labels_ignores_instance_ids_and_rejects_unknown_labels():
    assert compact.map_labels(np.array([10, 10 | (7 << 16), 252 | (65535 << 16), 0], dtype=np.uint32)).tolist() == [1, 1, 1, 0]
    with pytest.raises(compact.CompactError, match=r"\[2, 77\]"):
        compact.map_labels(np.array([10, 77, 2, 77], dtype=np.uint32))


# ---------------------------------------------------------------------------- one frame

def test_encode_gives_the_documented_values():
    points = np.array([[1.234, -0.006, 80.0, 0.0], [-12.344, 0.004, -1.999, 1.0], [0.0, 326.99, -326.99, 0.5]],
                      dtype=np.float32)
    xyz, intensity, label, errors = compact.encode_frame(points, np.array([40, 252, 99], dtype=np.uint32))
    assert xyz.dtype == np.int16 and intensity.dtype == np.uint8 and label.dtype == np.uint8
    assert xyz.tolist() == [[123, -1, 8000], [-1234, 0, -200], [0, 32699, -32699]]
    assert intensity.tolist() == [0, 255, 128]
    assert label.tolist() == [9, 1, 0]
    assert 0 < errors["xyz_m"] <= 0.005 and errors["intensity"] <= 0.5 / 255


def test_round_trip_keeps_order_counts_labels_and_is_within_the_error_bound():
    rng = np.random.default_rng(0)
    points, raw = fake_scan(rng, 20_000)
    xyz, intensity, label, errors = compact.encode_frame(points, raw)
    restored, restored_raw = compact.decode_frame(xyz, intensity, label)

    assert restored.dtype == np.float32 and restored.shape == points.shape
    assert restored_raw.dtype == np.uint32 and restored_raw.shape == raw.shape
    difference = np.abs(restored.astype(np.float64) - points.astype(np.float64))
    assert 0.004 < difference[:, :3].max() <= 0.005 + restore_data.FLOAT32_SLACK_M   # close to, never above, 0.5 cm
    assert difference[:, 3].max() <= 0.5 / 255 + 1e-6
    assert errors["xyz_m"] <= 0.005 + 1e-9
    assert np.array_equal(compact.map_labels(restored_raw), compact.map_labels(raw))   # identical after mapping
    assert restored_raw.max() < 2**16                                                  # instance ids are gone
    # the same point stays at the same index: a shuffled scan decodes to the shuffled original
    order = rng.permutation(len(points))
    shuffled, _ = compact.decode_frame(*compact.encode_frame(points[order], raw[order])[:3])
    assert np.array_equal(shuffled, restored[order])


@pytest.mark.parametrize("change, message", [
    (lambda p, l: (p.astype(np.float64), l), "float32"),
    (lambda p, l: (p[:, :3], l), "float32"),
    (lambda p, l: (p[:0], l[:0]), "empty"),
    (lambda p, l: (p, l[:-1]), "labels"),
    (lambda p, l: (np.where(np.arange(p.size).reshape(p.shape) == 5, np.nan, p).astype(np.float32), l), "NaN"),
    (lambda p, l: (np.where(np.arange(p.size).reshape(p.shape) == 4, 327.0, p).astype(np.float32), l), "int16"),
    (lambda p, l: (np.where(np.arange(p.size).reshape(p.shape) == 3, 1.01, p).astype(np.float32), l), "remission"),
    (lambda p, l: (p, np.where(np.arange(len(l)) == 2, 12345, l).astype(np.uint32)), "learning_map"),
])
def test_encode_rejects_scans_that_do_not_fit(change, message):
    points, raw = fake_scan(np.random.default_rng(1), 50)
    with pytest.raises(compact.CompactError, match=message):
        compact.encode_frame(*change(points, raw))


# ---------------------------------------------------------------------------- shards

def test_shard_plan_covers_every_frame_once_in_54_shards():
    per_sequence = splits.frames_per_sequence()
    plans = {seq: compact.shard_plan(seq) for seq in per_sequence}
    assert sum(len(plan) for plan in plans.values()) == 54   # PLAN §12
    for seq, plan in plans.items():
        assert [k for k, _ in plan] == list(range(len(plan)))
        assert [f for _, frames in plan for f in frames] == list(range(per_sequence[seq]))
        assert all(0 < len(frames) <= 500 for _, frames in plan)
    assert compact.shard_plan(4) == [(0, range(0, 271))]
    assert compact.shard_plan(6, first_frames=3) == [(0, range(0, 3))]
    assert compact.shard_name(4, 0) == "seq04/shard000.npz"


def test_shard_file_round_trip_and_damage_detection(tmp_path):
    rng = np.random.default_rng(2)
    encoded = [compact.encode_frame(*fake_scan(rng, n))[:3] for n in (30, 1, 45)]
    path = tmp_path / compact.shard_name(4, 0)
    compact.write_shard(path, 4, range(7, 10), encoded)
    shard = compact.read_shard(path)
    assert int(shard["sequence"]) == 4 and shard["frames"].tolist() == [7, 8, 9]
    assert shard["points"].tolist() == [30, 1, 45] and shard["offsets"].tolist() == [0, 30, 31, 76]
    for index, frame in enumerate(encoded):
        assert all(np.array_equal(a, b) for a, b in zip(compact.frame_of(shard, index), frame))
    assert len(compact.sha256_of(path)) == 64

    with pytest.raises(compact.CompactError, match="encoded frames"):
        compact.write_shard(tmp_path / "x.npz", 4, range(0, 2), encoded)
    shard["offsets"][1] += 1   # a shard whose parts disagree must not load
    np.savez(tmp_path / "bad.npz", **shard)
    with pytest.raises(compact.CompactError, match="do not agree"):
        compact.read_shard(tmp_path / "bad.npz")


# ---------------------------------------------------------------------------- pack -> restore, on fake source zips

@pytest.fixture
def fake_kitti(tmp_path, monkeypatch):
    """Source zips with the real paths and the real frame count of sequence 06 (router_dev), but tiny scans."""
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    rng = np.random.default_rng(3)
    scans, labels = tmp_path / "velodyne.zip", tmp_path / "labels.zip"
    with zipfile.ZipFile(scans, "w", zipfile.ZIP_STORED) as zs, zipfile.ZipFile(labels, "w", zipfile.ZIP_DEFLATED) as zl:
        for frame in range(splits.frames_per_sequence()[6]):
            points, raw = fake_scan(rng, int(rng.integers(5, 40)))
            zs.writestr(pack_data.SCAN.format(6, frame), points.tobytes())
            zl.writestr(pack_data.LABEL.format(6, frame), raw.tobytes())
        zs.writestr(pack_data.SCAN.format(11, 0), b"\0" * 16)   # a hidden test sequence: must never be read
    return tmp_path, scans, labels


def run(module, monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    return _common.run_masked(module.main)


def test_pack_then_restore_reproduces_the_originals(fake_kitti, monkeypatch, capsys):
    tmp, scans, labels = fake_kitti
    pack_args = ("--sequences", 6, "--velodyne", scans, "--labels", labels, "--out", tmp / "compact", "--no-upload",
                 "--workers", 3, "--keep-originals", tmp / "originals")
    assert run(pack_data, monkeypatch, *pack_args) == 0
    manifest = json.loads((tmp / "compact" / "manifest.json").read_text())
    assert manifest["sequences"] == {"06": {"shards": 3, "frames": 1101, "points": manifest["sequences"]["06"]["points"],
                                            "complete": True}}
    assert manifest["complete"] is False                       # only one of the eleven sequences is there
    assert [d["frames"] for d in manifest["shards"]] == [500, 500, 101]
    pack_report = json.loads((tmp / "results" / "data" / "pack_report.json").read_text())
    assert pack_report["shards_packed"] == 3 and pack_report["max_xyz_error_cm"] <= 0.5 + 1e-7
    assert sum(pack_report["label_points"]) == pack_report["points"]

    restore_args = ("--roles", "router_dev", "--shards", tmp / "compact", "--out", tmp / "data", "--workers", 3,
                    "--compare-with", tmp / "originals")
    assert run(restore_data, monkeypatch, *restore_args) == 0
    report = json.loads((tmp / "results" / "data" / "restore_report.json").read_text())
    assert report["comparison_passed"] is True and report["frames_checked_by_role"] == {"router_dev": 1101}
    comparison = report["comparison_with_originals"]
    assert comparison["frames"] == 1101 and comparison["points"] == pack_report["points"]
    assert comparison["label_mismatches"] == 0 and comparison["count_mismatches"] == 0
    assert 0.004 < comparison["max_xyz_error_m"] <= 0.005 + restore_data.FLOAT32_SLACK_M
    assert splits.check_on_disk(tmp / "data" / "dataset", "router_dev") == 1101

    # both scripts are safe to repeat: nothing is packed or restored a second time
    capsys.readouterr()
    assert run(pack_data, monkeypatch, *pack_args) == 0 and run(restore_data, monkeypatch, *restore_args) == 0
    out = capsys.readouterr().out
    assert out.count("already done, skipped") == 3 and out.count("already restored") == 3


def test_restore_notices_a_changed_original_and_a_damaged_shard(fake_kitti, monkeypatch, capsys):
    tmp, scans, labels = fake_kitti
    assert run(pack_data, monkeypatch, "--sequences", 6, "--velodyne", scans, "--labels", labels, "--out",
               tmp / "compact", "--no-upload", "--keep-originals", tmp / "originals") == 0

    # one point of one original gets another class: the comparison must fail
    label_file = restore_data.frame_paths(tmp / "originals", 6, 700)[1]
    raw = np.fromfile(label_file, dtype="<u4")
    raw[0] = 10 if compact.map_labels(raw[:1])[0] != 1 else 40
    raw.tofile(label_file)
    assert run(restore_data, monkeypatch, "--sequences", 6, "--shards", tmp / "compact", "--out", tmp / "data",
               "--compare-with", tmp / "originals") == 1
    assert "points whose mapped label differs:   1" in capsys.readouterr().out

    # one byte of a shard changes: its sha256 no longer matches the manifest
    shard = tmp / "compact" / compact.shard_name(6, 1)
    data = bytearray(shard.read_bytes())
    data[len(data) // 2] ^= 1
    shard.write_bytes(data)
    assert run(restore_data, monkeypatch, "--sequences", 6, "--shards", tmp / "compact", "--out", tmp / "data2") == 1
    assert "sha256 differs" in capsys.readouterr().out


def test_smoke_test_shards_are_marked_partial_and_refused_by_default(fake_kitti, monkeypatch, capsys):
    tmp, scans, labels = fake_kitti
    assert run(pack_data, monkeypatch, "--sequences", 6, "--velodyne", scans, "--labels", labels, "--out",
               tmp / "compact", "--first-frames", 4) == 0   # no token is set: this would fail if it tried to upload
    manifest = json.loads((tmp / "compact" / "manifest.json").read_text())
    assert manifest["shards"][0]["partial"] is True and manifest["sequences"]["06"]["complete"] is False
    assert run(restore_data, monkeypatch, "--sequences", 6, "--shards", tmp / "compact", "--out", tmp / "data") == 1
    assert "not completely in the data source" in capsys.readouterr().out
    assert run(restore_data, monkeypatch, "--sequences", 6, "--shards", tmp / "compact", "--out", tmp / "data",
               "--allow-partial") == 0
    assert len(list((tmp / "data" / "dataset" / "sequences" / "06" / "velodyne").glob("*.bin"))) == 4
