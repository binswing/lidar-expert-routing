"""Class frequencies and loss weights, fitted on one role (docs/PLAN.md §4 rule 5, §5, §7).

The counts come from data/class_counts.json: points per mapped label for every
sequence, counted from the label zip (day-1 check b) and equal to the manifest of
the packed data. A weight is always fitted on the role that the model trains on:
the experts on expert_train, the router and the learned baselines on router_train.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from protocol import splits

COUNTS = Path(__file__).resolve().parents[1] / "data" / "class_counts.json"
NUM_CLASSES = 19


def _counts() -> dict:
    return json.loads(COUNTS.read_text(encoding="utf-8"))


def label_points(role: str) -> list[int]:
    """Points per mapped label (0 = unlabeled, 1..19 = the classes) in all sequences of a role."""
    per_sequence = _counts()["points_per_mapped_label"]
    rows = [per_sequence[f"{seq:02d}"] for seq in splits.sequences(role)]
    return [sum(column) for column in zip(*rows)]


def raw_label_points(role: str) -> dict[int, int]:
    """Points per raw SemanticKITTI label in all sequences of a role."""
    per_sequence = _counts()["points_per_raw_label"]
    total: dict[int, int] = {}
    for seq in splits.sequences(role):
        for raw, n in per_sequence[f"{seq:02d}"].items():
            total[int(raw)] = total.get(int(raw), 0) + n
    return dict(sorted(total.items()))


def content(role: str) -> dict[int, float]:
    """Share of every raw label among ALL points of the role, unlabeled ones included.

    This is the `content` table of CENet's label config, from which upstream computes its
    class weights 1 / (share of the class + 0.001) (PLAN §5.2 item 2). Raw labels of the
    learning map that have no point in the role get 0.
    """
    import yaml

    points = raw_label_points(role)
    total = sum(points.values())
    classes = yaml.safe_load((COUNTS.parents[1] / "configs" / "semantickitti_classes.yaml").read_text(encoding="utf-8"))
    return {raw: points.get(raw, 0) / total for raw in sorted(classes["learning_map"])}


def frequencies(role: str) -> list[float]:
    """f_c for train ids 0..18: the share of each class among the labelled points of the role."""
    points = label_points(role)[1:]
    labelled = sum(points)
    return [n / labelled for n in points]


def log_weights(role: str) -> list[float]:
    """-ln(f_c), the formula behind Pointcept's hard-coded SemanticKITTI weights (PLAN §5.1 item 4).

    A class with no point in the role gets weight 0. That changes nothing, because no
    target has that class (PLAN §16, 13 Nov).
    """
    return [-math.log(f) if f > 0 else 0.0 for f in frequencies(role)]
