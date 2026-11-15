"""scripts/eval_expert.py: scoring stored expert outputs on a router-side split (docs/PLAN.md §9)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

import synthetic_scans as synthetic  # tests/synthetic_scans.py; pytest puts this folder on the import path
from eval import metrics
from protocol import compact, dumps
from scripts import _common, eval_expert

FRAMES = [0, 550, 1100]            # the frames a sample of 3 picks from router_dev (sequence 06)
ROAD, BUILDING, VEGETATION = 8, 12, 14   # train ids of the three classes the synthetic scans contain


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["eval_expert.py", *map(str, argv)])
    return _common.run_masked(eval_expert.main)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three synthetic router_dev scans, a perfect "spunet" and a "cenet" that says road everywhere."""
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    synthetic.write_tree(tmp_path / "data", {6: FRAMES})
    labels = {}
    for frame in FRAMES:
        scan = dumps.scan_path(tmp_path / "data", 6, frame)
        raw = np.fromfile(str(scan).replace("velodyne", "labels").replace(".bin", ".label"), dtype="<u4")
        target = metrics.train_ids(compact.map_labels(raw)).astype(np.int64)
        labels[frame] = target
        logits = np.zeros((len(target), 19))
        logits[np.arange(len(target)), np.where(target == 255, 0, target)] = 12.0       # right on every labelled point
        dumps.write_frame(tmp_path / "dumps", "spunet", 6, frame, logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)))
        logits = np.zeros((len(target), 19))
        logits[:, ROAD] = 3.0
        dumps.write_frame(tmp_path / "dumps", "cenet", 6, frame, logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)))
    return tmp_path, np.concatenate(list(labels.values()))


def args(tmp, expert):
    return ("--expert", expert, "--role", "router_dev", "--dumps", tmp / "dumps", "--data-root", tmp / "data",
            "--frames-per-role", 3)


def test_a_perfect_expert_scores_one_on_the_classes_that_occur(world, monkeypatch, capsys):
    tmp, target = world
    assert run(monkeypatch, *args(tmp, "spunet")) == 0
    out = capsys.readouterr().out
    report = json.loads((tmp / "results" / "eval" / "spunet_router_dev_sample.json").read_text())
    assert report["sample_only"] is True and report["frames"] == 3
    assert report["points"] == int((target != 255).sum())                 # unlabeled points are not scored
    assert report["miou"] == 1.0 and report["accuracy"] == 1.0 and report["miou_seen_classes"] == 1.0
    assert {name for name, value in report["iou"].items() if value is not None} == {"road", "building", "vegetation"}
    assert report["nll"] < 1e-3 and report["ece"] < 1e-3
    assert sum(b["points"] for b in report["range_bins"]) == report["points"]
    assert "A SAMPLE of the split" in out and "mIoU over the 19 classes:               100.0%" in out and "car   n/a" in out
    frames = np.load(tmp / "results" / "eval" / "spunet_router_dev_sample_frame_confusions.npy")
    assert frames.shape == (3, 19, 19) and frames.sum() == report["points"]
    confusion = np.array(report["confusion_rows_true_columns_predicted"])
    assert confusion.shape == (19, 19) and np.array_equal(confusion, frames.sum(axis=0))
    road = report["class_diagnostics"]["road"]
    assert road["points"] == int((target == ROAD).sum()) and road["recall"] == 1.0 and road["precision"] == 1.0
    assert road["mostly_taken_for"] is None and "never taken for another class" in out
    assert report["class_diagnostics"]["car"] == {"points": 0, "recall": None, "precision": None,
                                                  "mostly_taken_for": None, "taken_for_share": None}
    assert "no labelled point" in out


def test_an_expert_that_always_says_road_gets_the_hand_computed_scores(world, monkeypatch, capsys):
    tmp, target = world
    assert run(monkeypatch, *args(tmp, "cenet")) == 0
    report = json.loads((tmp / "results" / "eval" / "cenet_router_dev_sample.json").read_text())
    scored = target[target != 255]
    road_share = float((scored == ROAD).mean())
    assert report["iou"]["road"] == pytest.approx(road_share)             # TP / (TP + FP + FN) = road / all scored
    assert report["iou"]["building"] == 0.0 and report["iou"]["vegetation"] == 0.0 and report["iou"]["car"] is None
    assert report["miou"] == pytest.approx(road_share / 3)                # the mean over the three classes present
    assert report["accuracy"] == pytest.approx(road_share)
    notes = report["class_diagnostics"]
    assert notes["road"]["recall"] == 1.0 and notes["road"]["precision"] == pytest.approx(road_share)
    assert notes["building"] == {"points": int((scored == BUILDING).sum()), "recall": 0.0, "precision": None,
                                 "mostly_taken_for": "road", "taken_for_share": 1.0}
    assert "taken for road 100.0%" in capsys.readouterr().out
    confusion = np.array(report["confusion_rows_true_columns_predicted"])
    assert confusion[BUILDING, ROAD] == (scored == BUILDING).sum() and confusion[:, BUILDING].sum() == 0
    confidence = float(np.exp(3.0) / (np.exp(3.0) + 18))                  # the same for every point
    assert report["ece"] == pytest.approx(abs(road_share - confidence), abs=2e-3)
    assert report["nll"] == pytest.approx(-(road_share * np.log(confidence)
                                            + (1 - road_share) * np.log((1 - confidence) / 18)), rel=1e-3)


def test_missing_outputs_and_the_final_split_are_refused(world, monkeypatch, capsys):
    tmp, _ = world
    dumps.frame_path(tmp / "dumps", "spunet", 6, 550).unlink()
    assert run(monkeypatch, *args(tmp, "spunet")) == 1
    assert "1 of 3 frames of router_dev have no spunet output" in capsys.readouterr().out
    with pytest.raises(SystemExit):                                       # final_eval is not a choice of this script
        run(monkeypatch, "--expert", "spunet", "--role", "final_eval")
    assert not (tmp / "results" / "eval").exists()
