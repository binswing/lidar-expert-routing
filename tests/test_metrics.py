"""Metric tests (docs/PLAN.md §13): every definition of §9 on examples small enough to compute by hand."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from eval import metrics
from eval.metrics import IGNORE

C = 19
CFG = metrics.load_config()


def one_hot(classes, num_classes=C):
    return np.eye(num_classes)[np.asarray(classes)]


def peaked(pred, confidence, num_classes=C):
    """Distributions with `confidence` on `pred` and the rest spread evenly."""
    prob = np.full((len(pred), num_classes), 0.0)
    prob += ((1 - np.asarray(confidence)) / (num_classes - 1))[:, None]
    prob[np.arange(len(pred)), pred] = confidence
    return prob


def near(xyz_count):
    return np.tile([[1.0, 0.0, 0.0]], (xyz_count, 1))


def assert_close(a, b):
    """Equal up to rounding, through nested dicts and lists (None must match None)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_close(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_close(x, y)
    elif isinstance(a, float) and isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12)
    else:
        assert a == b


# ---------------------------------------------------------------------------- config and labels

def test_config_and_train_ids():
    assert CFG["num_classes"] == 19 and CFG["range_bins"] == [0, 10, 20, 30, 40, float("inf")]
    excluded = {CFG["class_names"][i] for i in range(C) if i not in CFG["seen_classes"]}
    assert excluded == {"bicyclist", "motorcyclist"} and len(CFG["seen_classes"]) == 17   # S4
    assert metrics.train_ids(np.array([0, 1, 9, 19], dtype=np.uint8)).tolist() == [IGNORE, 0, 8, 18]


# ---------------------------------------------------------------------------- IoU

def test_hand_computed_three_class_example():
    target = np.array([0, 0, 0, 1, 1, 2])
    pred = np.array([0, 0, 1, 1, 2, 2])
    confusion = metrics.confusion_matrix(target, pred, 3)
    assert confusion.tolist() == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]        # rows: truth, columns: prediction
    assert metrics.iou_per_class(confusion).tolist() == pytest.approx([2 / 3, 1 / 3, 1 / 2])
    assert metrics.miou(confusion) == pytest.approx(0.5)
    assert metrics.accuracy(confusion) == pytest.approx(4 / 6)


def test_absent_class_is_not_available_instead_of_zero():
    target = np.array([0, 0, 0, 1, 1, 2, 0])
    pred = np.array([0, 0, 1, 1, 2, 2, 3])                                 # class 3 is predicted once, never true
    iou = metrics.iou_per_class(metrics.confusion_matrix(target, pred, 4))
    assert math.isnan(iou[3])
    assert iou[:3].tolist() == pytest.approx([2 / 4, 1 / 3, 1 / 2])        # the wrong "3" still costs class 0
    assert metrics.miou(metrics.confusion_matrix(target, pred, 4)) == pytest.approx((1 / 2 + 1 / 3 + 1 / 2) / 3)
    assert math.isnan(metrics.miou(np.zeros((4, 4))))
    assert metrics.miou(metrics.confusion_matrix(target, pred, 4), classes=[1, 3]) == pytest.approx(1 / 3)


def test_unlabeled_points_are_never_scored():
    target = np.array([0, 1, IGNORE, IGNORE])
    pred = np.array([0, 1, 5, 99])                                          # anything may be predicted there
    assert metrics.confusion_matrix(target, pred, 3).sum() == 2
    with pytest.raises(ValueError, match="class id"):
        metrics.confusion_matrix(np.array([0, 1]), np.array([0, 3]), 3)
    with pytest.raises(ValueError, match="shape"):
        metrics.confusion_matrix(np.array([0, 1]), np.array([0]), 3)


# ---------------------------------------------------------------------------- calibration

def test_perfect_one_hot_predictions():
    target = np.arange(C).repeat(3)
    evaluator = metrics.Evaluator()
    evaluator.add(target, near(len(target)), prob=one_hot(target))
    result = evaluator.summary()
    assert result["miou"] == 1.0 and result["accuracy"] == 1.0 and result["miou_seen_classes"] == 1.0
    assert result["ece"] == 0.0 and result["nll"] == 0.0 and result["brier"] == 0.0
    assert all(v == 1.0 for v in result["iou"].values())


def test_known_ece_example():
    # two points at confidence 0.9, one right and one wrong; two at 0.6, both right
    target = np.array([3, 4, 5, 6])
    prob = peaked(np.array([3, 7, 5, 6]), np.array([0.9, 0.9, 0.6, 0.6]))
    sums = metrics.calibration_sums(prob, target, 15, 1e-12)
    assert sums["bin_n"].tolist() == [0] * 8 + [2] + [0] * 4 + [2, 0]       # bins (8/15, 9/15] and (13/15, 14/15]
    assert metrics.ece(sums) == pytest.approx(0.5 * abs(0.5 - 0.9) + 0.5 * abs(1.0 - 0.6))   # = 0.4
    assert metrics.nll(sums) == pytest.approx(-(math.log(0.9) + math.log(0.1 / 18) + 2 * math.log(0.6)) / 4)


def test_uniform_distribution():
    target = np.array([0, 7, 18, IGNORE])
    sums = metrics.calibration_sums(np.full((4, C), 1 / C), target, 15, 1e-12)
    assert sums["n"] == 3
    assert metrics.brier(sums) == pytest.approx(1 - 1 / C)
    assert metrics.nll(sums) == pytest.approx(math.log(C))
    assert metrics.ece(sums) == pytest.approx(abs(1 / 3 - 1 / C))           # class 0 is the argmax of a flat row


def test_nll_is_clamped_and_brier_of_a_confident_miss_is_two():
    sums = metrics.calibration_sums(one_hot([1]), np.array([0]), 15, 1e-12)
    assert metrics.nll(sums) == pytest.approx(-math.log(1e-12)) and metrics.brier(sums) == pytest.approx(2.0)
    assert metrics.ece(sums) == pytest.approx(1.0)


# ---------------------------------------------------------------------------- range

def test_range_is_the_3d_distance():
    xyz = np.array([[3, 4, 0], [6, 8, 0], [0, 0, 25], [20, 0, 22.4], [30, 0, 0], [0, -40, 0], [1e5, 0, 0],
                    [9.999, 0, 0]], dtype=np.float32)
    assert metrics.point_range(xyz)[:3].tolist() == pytest.approx([5, 10, 25])
    # [20, 0, 22.4] is 20 m away on the ground plane but 30.03 m in 3D: it belongs to the 30-40 m bin
    assert metrics.range_bin(xyz, CFG["range_bins"]).tolist() == [0, 1, 2, 3, 3, 4, 4, 0]


def test_range_bins_and_far_subset_of_the_evaluator():
    #            r = 5      r = 15      r = 30      r = 35      r = 50
    xyz = np.array([[5, 0, 0], [0, 15, 0], [0, 0, 30], [35, 0, 0], [0, 50, 0]], dtype=np.float32)
    target = np.array([0, 0, 0, 1, 1])
    pred = np.array([0, 1, 0, 1, 0])
    evaluator = metrics.Evaluator()
    evaluator.add(target, xyz, pred=pred)
    result = evaluator.summary()
    assert [b["points"] for b in result["range_bins"]] == [1, 1, 0, 2, 1]
    assert [(b["from_m"], b["to_m"]) for b in result["range_bins"]] == [(0, 10), (10, 20), (20, 30), (30, 40), (40, None)]
    assert [b["miou"] for b in result["range_bins"]] == [1.0, 0.0, None, 1.0, 0.0]   # an empty bin is n/a
    # far subset (r >= 30): truth [0, 1, 1], prediction [0, 1, 0] -> IoU 1/2 for both classes
    assert result["far"] == {"from_m": 30, "points": 3, "miou": pytest.approx(0.5)}
    assert result["points"] == 5 and "ece" not in result


# ---------------------------------------------------------------------------- oracle

def test_oracle_takes_the_expert_that_gives_the_true_class_more_probability():
    target = np.array([0, 0, 1, 1, IGNORE])
    a = peaked(np.array([0, 2, 1, 2, 3]), np.array([0.9, 0.8, 0.7, 0.6, 0.9]))   # right, wrong, right, wrong
    b = peaked(np.array([1, 0, 1, 0, 4]), np.array([0.8, 0.6, 0.9, 0.5, 0.9]))   # wrong, right, right, wrong
    probs = np.stack([a, b])
    oracle = metrics.oracle_prediction(probs, target)
    assert oracle[:3].tolist() == [0, 0, 1]
    assert oracle[3] == 0     # both wrong: b gives class 1 more probability (0.5/18 > 0.4/18), so b's argmax is scored
    either = metrics.either_right_prediction(probs, target)
    assert either.tolist() == oracle.tolist()

    def score(pred):
        return metrics.miou(metrics.confusion_matrix(target, pred, C))
    assert score(oracle) == pytest.approx(score(either)) == pytest.approx((2 / 3 + 1 / 2) / 2)
    assert score(a.argmax(1)) == pytest.approx(1 / 2) and score(b.argmax(1)) == pytest.approx(1 / 3)
    assert score(oracle) > max(score(a.argmax(1)), score(b.argmax(1)))


def test_oracle_bounds_on_random_experts():
    rng = np.random.default_rng(0)
    target = rng.integers(0, C, 5000)
    target[rng.random(5000) < 0.1] = IGNORE
    probs = rng.dirichlet(np.full(C, 0.3), size=(2, 5000))
    # make each expert right on a good share of points
    for k in range(2):
        hit = (rng.random(5000) < 0.6) & (target != IGNORE)
        probs[k, hit] = peaked(target[hit], rng.uniform(0.4, 1.0, hit.sum()))
    labelled = target != IGNORE
    right = probs.argmax(2)[:, labelled] == target[labelled]
    oracle = metrics.oracle_prediction(probs, target)[labelled] == target[labelled]
    either = metrics.either_right_prediction(probs, target)[labelled] == target[labelled]

    assert (either == right.any(axis=0)).all()                # right exactly where at least one expert is right
    assert (either >= right[0]).all() and (either >= right[1]).all() and (either >= oracle).all()
    assert either.mean() > max(right[0].mean(), right[1].mean())
    # the oracle is at least as accurate as each expert here, and never worse than both at a point
    assert oracle.mean() >= max(right[0].mean(), right[1].mean())
    assert (oracle >= right.all(axis=0)).all()


def test_the_likelihood_oracle_is_not_a_strict_upper_bound():
    # expert a is right with 0.40 on the true class; expert b gives it 0.45 but puts 0.50 on another class
    target = np.array([0])
    a = np.zeros((1, C)); a[0, :3] = [0.40, 0.30, 0.30]
    b = np.zeros((1, C)); b[0, :3] = [0.45, 0.50, 0.05]
    probs = np.stack([a, b])
    assert metrics.oracle_prediction(probs, target).tolist() == [1]          # b's argmax: wrong although a was right
    assert metrics.either_right_prediction(probs, target).tolist() == [0]


def test_oracle_tie_goes_to_an_expert_that_is_right():
    target = np.array([0, 0])
    a = np.zeros((2, C)); a[:, :2] = [0.40, 0.60]                            # wrong, 0.40 on the true class
    b = np.zeros((2, C)); b[:, :3] = [0.40, 0.30, 0.30]                      # right, also 0.40 on the true class
    assert metrics.oracle_prediction(np.stack([a, b]), target).tolist() == [0, 0]
    assert metrics.oracle_prediction(np.stack([b, a]), target).tolist() == [0, 0]


def test_gap_closed():
    assert metrics.gap_closed(62.0, 60.0, 65.0) == pytest.approx(0.4)
    assert metrics.gap_closed(59.0, 60.0, 65.0) == pytest.approx(-0.2)


# ---------------------------------------------------------------------------- the evaluator

def random_frame(rng, n):
    target = rng.integers(0, C, n).astype(np.uint8)
    target[rng.random(n) < 0.2] = IGNORE
    prob = rng.dirichlet(np.full(C, 0.5), size=n)
    xyz = rng.normal(0, 25, (n, 3))
    return target, xyz, prob


def test_frame_by_frame_equals_all_at_once():
    rng = np.random.default_rng(1)
    frames = [random_frame(rng, n) for n in (400, 1, 250, 900)]
    one, many = metrics.Evaluator(), metrics.Evaluator(per_frame=True)
    one.add(*(np.concatenate([f[i] for f in frames]) for i in range(2)), prob=np.concatenate([f[2] for f in frames]))
    for group, (target, xyz, prob) in enumerate(frames):
        many.add(target, xyz, prob=prob, group=group)
    a, b = one.summary(), many.summary()
    assert a.pop("frames") == 1 and b.pop("frames") == 4
    assert_close(json.loads(json.dumps(a, allow_nan=False)), json.loads(json.dumps(b, allow_nan=False)))   # valid JSON too
    assert np.array_equal(np.sum(many.per_frame, axis=0), many.confusion.sum(axis=0)) and many.groups == [0, 1, 2, 3]
    # the overall matrix is the sum over the range bins, and the far subset is the last two bins
    assert a["points"] == sum(bin_["points"] for bin_ in a["range_bins"])
    assert a["far"]["points"] == sum(bin_["points"] for bin_ in a["range_bins"][3:])


def test_seen_class_miou_leaves_out_bicyclist_and_motorcyclist():
    names = CFG["class_names"]
    car, bicyclist, motorcyclist = names.index("car"), names.index("bicyclist"), names.index("motorcyclist")
    target = np.array([car, car, bicyclist, motorcyclist])
    pred = np.array([car, car, car, motorcyclist])                           # the bicyclist is called a car
    evaluator = metrics.Evaluator()
    evaluator.add(target, near(4), pred=pred)
    result = evaluator.summary()
    assert result["iou"]["car"] == pytest.approx(2 / 3) and result["iou"]["bicyclist"] == 0.0
    assert result["iou"]["road"] is None
    assert result["miou"] == pytest.approx((2 / 3 + 0 + 1) / 3)              # 19-class rule: the classes present
    assert result["miou_seen_classes"] == pytest.approx(2 / 3)               # S4: car only


def test_evaluator_rejects_wrong_inputs():
    evaluator = metrics.Evaluator()
    target = np.array([0, 1])
    with pytest.raises(ValueError, match="exactly one"):
        evaluator.add(target, near(2))
    with pytest.raises(ValueError, match="log-probabilities"):
        evaluator.add(target, near(2), prob=np.log(one_hot(target) + 1e-3))
    with pytest.raises(ValueError, match="prob must be"):
        evaluator.add(target, near(2), prob=np.full((2, 3), 1 / 3))
    with pytest.raises(ValueError, match="xyz must be"):
        evaluator.add(target, near(3), pred=target)
    with pytest.raises(ValueError, match="pred must be"):
        evaluator.add(target, near(2), pred=np.array([0]))
    with pytest.raises(ValueError, match="class id"):
        evaluator.add(target, near(2), pred=np.array([0, 19]))
    assert evaluator.frames == 0 and evaluator.confusion.sum() == 0 and evaluator.has_prob is None   # nothing was counted
    evaluator.add(target, near(2), pred=target)
    with pytest.raises(ValueError, match="either prob"):
        evaluator.add(target, near(2), prob=one_hot(target))


# ---------------------------------------------------------------------------- seeds, the claim, the bootstrap

def test_seed_statistics_and_the_primary_rule():
    assert metrics.seed_stats([60, 62, 61]) == {"mean": 61.0, "range": 2.0, "values": [60.0, 62.0, 61.0]}
    won = metrics.primary_rule([60, 61, 62], [58, 58.5, 59])                 # difference 2.5 > max(2, 1)
    assert won["win"] is True and won["difference"] == pytest.approx(2.5) and won["threshold"] == pytest.approx(2.0)
    assert metrics.primary_rule([60, 61, 62], [59, 59.5, 60])["win"] is False      # 1.5 is inside the seed range
    assert metrics.primary_rule([60, 61, 62], [58, 59, 60])["win"] is False        # exactly equal is not a win
    assert metrics.primary_rule([58, 58.5, 59], [60, 61, 62])["win"] is False
    assert metrics.better_stacking([60, 61, 62], [60.5, 61.5, 62.5]) == "6b"
    assert metrics.better_stacking([60, 61, 62], [60, 61, 62]) == "6"


def test_block_bootstrap():
    rng = np.random.default_rng(2)
    frames, groups = 150, np.array([9] * 120 + [10] * 30)
    target = [rng.integers(0, 3, 60) for _ in range(frames)]
    good = np.stack([metrics.confusion_matrix(t, np.where(rng.random(60) < 0.9, t, (t + 1) % 3), 3) for t in target])
    bad = np.stack([metrics.confusion_matrix(t, np.where(rng.random(60) < 0.6, t, (t + 1) % 3), 3) for t in target])
    kwargs = dict(block_frames=50, resamples=200, seed=0)

    same = metrics.block_bootstrap_difference(good, good, groups, **kwargs)
    assert same["difference"] == 0.0 and same["ci95"] == [0.0, 0.0]
    assert same["blocks"] == 4                                               # 50 + 50 + 20 in sequence 9, 30 in sequence 10
    result = metrics.block_bootstrap_difference(good, bad, groups, **kwargs)
    assert result["difference"] == pytest.approx(metrics.miou(good.sum(0)) - metrics.miou(bad.sum(0)))
    assert 0 < result["ci95"][0] < result["difference"] < result["ci95"][1]
    assert result == metrics.block_bootstrap_difference(good, bad, groups, **kwargs)          # same seed, same result
    fine = dict(block_frames=10, resamples=200)                                               # 15 blocks: many outcomes
    assert (metrics.block_bootstrap_difference(good, bad, groups, seed=0, **fine)["ci95"]
            != metrics.block_bootstrap_difference(good, bad, groups, seed=1, **fine)["ci95"])
    with pytest.raises(ValueError, match="consecutive"):
        metrics.block_bootstrap_difference(good, bad, np.tile([9, 10], 75), **kwargs)
    with pytest.raises(ValueError, match="same frames"):
        metrics.block_bootstrap_difference(good, bad[:-1], groups, **kwargs)
    assert same["share_above_zero"] == 0.0 and result["share_above_zero"] == 1.0
    assert result["frames_per_block"] == [20, 30, 50] and result["seeds"] == [1, 1]


def test_block_bootstrap_with_several_seeds_takes_their_mean_on_the_same_blocks():
    rng = np.random.default_rng(3)
    frames, groups = 120, np.array([6] * 120)
    target = [rng.integers(0, 3, 60) for _ in range(frames)]

    def method(right: float) -> np.ndarray:
        return np.stack([metrics.confusion_matrix(t, np.where(rng.random(60) < right, t, (t + 1) % 3), 3) for t in target])

    good, middle, bad = method(0.9), method(0.75), method(0.6)
    kwargs = dict(block_frames=10, resamples=300, seed=0)
    one = metrics.block_bootstrap_difference(good, bad, groups, **kwargs)
    assert metrics.block_bootstrap_difference(good[None], bad, groups, **kwargs) == {**one}     # one seed, either shape
    tripled = metrics.block_bootstrap_difference(np.stack([good] * 3), bad, groups, **kwargs)
    assert tripled["ci95"] == one["ci95"] and tripled["difference"] == one["difference"] and tripled["seeds"] == [3, 1]

    seeds = metrics.block_bootstrap_difference(np.stack([good, middle, bad]), bad, groups, **kwargs)
    mean = np.mean([metrics.miou(m.sum(0)) for m in (good, middle, bad)])
    assert seeds["difference"] == pytest.approx(mean - metrics.miou(bad.sum(0)))
    assert seeds["ci95"][0] < seeds["difference"] < seeds["ci95"][1]
    # every seed and both methods see the same blocks: the same seeds in another order differ by exactly 0 in every resample
    swapped = metrics.block_bootstrap_difference(np.stack([good, bad]), np.stack([bad, good]), groups, **kwargs)
    assert swapped["ci95"] == [0.0, 0.0] and swapped["share_above_zero"] == 0.0
    with pytest.raises(ValueError, match="same frames"):
        metrics.block_bootstrap_difference(np.stack([good, bad]), bad[:-1], groups[:-1], **kwargs)
