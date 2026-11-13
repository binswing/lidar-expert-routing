"""Sanity checks for the fixed label and metric configs (docs/PLAN.md §4, §9)."""
from __future__ import annotations

from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"

# PLAN §4, in train-id order
PLAN_CLASSES = [
    "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person", "bicyclist",
    "motorcyclist", "road", "parking", "sidewalk", "other-ground", "building", "fence",
    "vegetation", "trunk", "terrain", "pole", "traffic-sign",
]


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def test_classes():
    cfg = _load("semantickitti_classes.yaml")
    assert cfg["num_classes"] == 19 and cfg["ignore_index"] == 255 and cfg["unlabeled"] == 0
    assert cfg["class_names"] == PLAN_CLASSES


def test_learning_map():
    lmap = _load("semantickitti_classes.yaml")["learning_map"]
    assert len(lmap) == 34  # the 34 raw labels of semantic-kitti-api
    assert all(isinstance(k, int) and 0 <= k < 2**16 for k in lmap)
    assert set(lmap.values()) == set(range(20))  # 0 = unlabeled, 1..19 = the classes
    # raw labels that map to unlabeled, and the moving classes folded into static ones
    assert {k for k, v in lmap.items() if v == 0} == {0, 1, 52, 99}
    assert (lmap[252], lmap[10]) == (1, 1) and (lmap[60], lmap[40]) == (9, 9)


def test_metrics_config():
    cfg = _load("metrics.yaml")
    assert cfg["num_classes"] == 19
    assert cfg["range"] == "3d_distance"
    assert cfg["range_bins"] == [0, 10, 20, 30, 40, float("inf")]
    assert cfg["far"] == 30
    assert cfg["ece_bins"] == 15
    assert cfg["nll_eps"] == 1e-12
    assert cfg["seeds"] == [0, 1, 2]
    assert cfg["miou_over"] == "classes_present"
    assert cfg["bootstrap"] == {"resamples": 1000, "block_frames": 50}
    assert cfg["seen_class_miou_excludes"] == ["bicyclist", "motorcyclist"]  # S4, PLAN §16 (13 Nov)


def test_learning_map_inv():
    cfg = _load("semantickitti_classes.yaml")
    inverse = cfg["learning_map_inv"]
    assert sorted(inverse) == list(range(20))
    assert all(cfg["learning_map"][raw] == mapped for mapped, raw in inverse.items())  # mapping back gives the class


def test_storage_config():
    cfg = _load("storage.yaml")
    assert {kind: repo["type"] for kind, repo in cfg["repos"].items()} == {
        "data": "dataset", "outputs": "dataset", "checkpoints": "model"}
    assert all(repo["id"].startswith(cfg["hf_user"] + "/") for repo in cfg["repos"].values())
