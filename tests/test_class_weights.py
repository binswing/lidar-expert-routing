"""Class counts and loss weights (docs/PLAN.md §4 rules 5 and 8, §5.1 item 4)."""
from __future__ import annotations

import json
import math

import pytest
import yaml

from protocol import class_weights, splits

CLASSES = yaml.safe_load((class_weights.COUNTS.parents[1] / "configs" / "semantickitti_classes.yaml").read_text())

# The weights hard-coded in Pointcept's configs/semantic_kitti/semseg-spunet-v1m1-0-base.py (commit 77f87ab),
# fitted by upstream on its own train split (sequences 00-07, 09, 10).
UPSTREAM_POINTCEPT = [3.1557, 8.7029, 7.8281, 6.1354, 6.3161, 7.9937, 8.9704, 10.1922, 1.6155, 4.2187, 1.9385, 5.5455,
                      2.0198, 2.6261, 1.3212, 5.1102, 2.5492, 5.8585, 7.3929]


def test_counts_file_covers_the_labelled_sequences_and_the_known_total():
    counts = json.loads(class_weights.COUNTS.read_text(encoding="utf-8"))
    assert counts["mapped_label_names"] == ["unlabeled"] + CLASSES["class_names"]
    assert sorted(counts["points_per_mapped_label"]) == [f"{s:02d}" for s in sorted(splits.frames_per_sequence())]
    assert all(len(row) == 20 for row in counts["points_per_mapped_label"].values())
    total = sum(sum(row) for row in counts["points_per_mapped_label"].values())
    assert total == 2_848_639_094  # PLAN §16: points in sequences 00-10

    # the raw-label counts, mapped with learning_map, give the mapped counts
    for seq, raw in counts["points_per_raw_label"].items():
        mapped = [0] * 20
        for label, n in raw.items():
            mapped[CLASSES["learning_map"][int(label)]] += n
        assert mapped == counts["points_per_mapped_label"][seq], seq


def test_role_counts_add_up_and_show_the_classes_missing_on_the_router_side():
    per_role = {role: class_weights.label_points(role) for role in splits.ROLES}
    assert sum(sum(points) for points in per_role.values()) == 2_848_639_094
    names = CLASSES["class_names"]
    absent = {role: [names[c] for c in range(19) if points[c + 1] == 0] for role, points in per_role.items()}
    assert absent == {"expert_train": [], "router_train": ["bicyclist", "motorcyclist"],
                      "router_dev": ["motorcyclist"], "final_eval": []}  # PLAN §4 rule 8
    assert sum(class_weights.raw_label_points("expert_train").values()) == sum(per_role["expert_train"])


def test_frequencies_are_shares_of_the_labelled_points():
    for role in splits.ROLES:
        f = class_weights.frequencies(role)
        assert len(f) == 19 and sum(f) == pytest.approx(1.0, abs=1e-12)
    points = class_weights.label_points("expert_train")
    assert class_weights.frequencies("expert_train")[0] == pytest.approx(points[1] / sum(points[1:]))  # car


def test_log_weights_follow_the_formula_and_are_close_to_upstream():
    weights = class_weights.log_weights("expert_train")
    assert weights == [pytest.approx(-math.log(f)) for f in class_weights.frequencies("expert_train")]
    # Same formula on a slightly different set of sequences (ours has no 06, 09, 10): the values must
    # be near upstream's. A wrong class order would move them by several units.
    differences = [ours - theirs for ours, theirs in zip(weights, UPSTREAM_POINTCEPT)]
    assert max(abs(d) for d in differences) < 0.6, differences
    assert sorted(range(19), key=weights.__getitem__)[:3] == sorted(range(19), key=UPSTREAM_POINTCEPT.__getitem__)[:3]


def test_a_class_without_points_gets_weight_zero():
    weights = class_weights.log_weights("router_train")
    names = CLASSES["class_names"]
    assert weights[names.index("bicyclist")] == 0.0 and weights[names.index("motorcyclist")] == 0.0
    assert all(w > 0 for i, w in enumerate(weights) if names[i] not in ("bicyclist", "motorcyclist"))


def test_content_is_the_share_of_every_raw_label_among_all_points():
    content = class_weights.content("expert_train")
    raw = class_weights.raw_label_points("expert_train")
    total = sum(class_weights.label_points("expert_train"))          # unlabeled points included
    assert set(content) == set(CLASSES["learning_map"])               # every raw label of the map, absent ones as 0
    assert sum(content.values()) == pytest.approx(1.0, abs=1e-12)
    assert content[40] == pytest.approx(raw[40] / total) and content[16] == 0.0   # road; on-rails has no point
    unlabeled = sum(v for k, v in content.items() if CLASSES["learning_map"][k] == 0)
    assert unlabeled == pytest.approx(class_weights.label_points("expert_train")[0] / total)
