"""Fusion without training: router/fusion.py and scripts/eval_fusion.py (docs/PLAN.md §8 baselines 2-3, §9 oracle)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

import synthetic_scans as synthetic  # tests/synthetic_scans.py; pytest puts this folder on the import path
from eval import metrics
from protocol import compact, dumps
from router import fusion
from scripts import _common, eval_fusion

FRAMES = [0, 550, 1100]                  # the frames a sample of 3 picks from router_dev (sequence 06)
ROAD, BUILDING, VEGETATION = 8, 12, 14   # train ids of the three classes the synthetic scans contain


def log_of(distribution: dict[int, float], n: int) -> np.ndarray:
    """(n, 19) log-probabilities: the given class probabilities, a trace of 1e-6 on every other class, normalised."""
    row = np.full(dumps.NUM_CLASSES, 1e-6)
    for class_id, p in distribution.items():
        row[class_id] = p
    return np.tile(np.log(row / row.sum()), (n, 1))


# ---------------------------------------------------------------------------- the two rules

def test_the_two_averages_are_the_arithmetic_and_the_geometric_mean():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, (2, 50, 19))
    logp = logits - np.log(np.exp(logits).sum(axis=2, keepdims=True))
    p = np.exp(logp)
    assert np.allclose(fusion.probabilities(logp[0]), p[0])
    assert np.allclose(fusion.mean_of_probabilities(list(logp)), (p[0] + p[1]) / 2)
    geometric = np.sqrt(p[0] * p[1])
    assert np.allclose(fusion.mean_of_log_probabilities(list(logp)), geometric / geometric.sum(axis=1, keepdims=True))
    for rule in (fusion.mean_of_probabilities, fusion.mean_of_log_probabilities):
        out = rule(list(logp))
        assert out.shape == (50, 19) and np.allclose(out.sum(axis=1), 1) and (out >= 0).all()
        assert np.allclose(rule([logp[0], logp[0]]), p[0])                 # two equal experts: that expert


def test_stored_rounding_does_not_change_the_result():
    """A stored row is float16 and sums to 1 only within 1e-3; a constant added to a row must not matter."""
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 3, (2, 200, 19))
    logp = logits - np.log(np.exp(logits).sum(axis=2, keepdims=True))
    shifted = [logp[0] + rng.normal(0, 1e-3, (200, 1)), logp[1] - 0.5]
    assert np.allclose(fusion.mean_of_probabilities(shifted), fusion.mean_of_probabilities(list(logp)))
    assert np.allclose(fusion.mean_of_log_probabilities(shifted), fusion.mean_of_log_probabilities(list(logp)))
    stored = [dumps.to_fp16(x) for x in logp]
    assert stored[0].dtype == np.float16
    assert np.abs(fusion.mean_of_probabilities(stored) - fusion.mean_of_probabilities(list(logp))).max() < 1e-3


def test_the_averages_can_disagree():
    """One expert is sure of A; the other prefers B and all but rules out A."""
    first = log_of({0: 0.9, 1: 0.1}, 1)
    second = log_of({1: 0.6, 0: 0.05, 2: 0.35}, 1)
    assert fusion.mean_of_probabilities([first, second]).argmax(axis=1).tolist() == [0]        # 0.475 against 0.35
    assert fusion.mean_of_log_probabilities([first, second]).argmax(axis=1).tolist() == [1]    # 0.212 against 0.245


def test_a_temperature_flattens_or_sharpens_and_keeps_the_most_likely_class():
    rng = np.random.default_rng(2)
    logits = rng.normal(0, 3, (300, 19))
    logp = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    as_stored, flat, sharp = (fusion.probabilities(logp, t) for t in (1.0, 2.5, 0.4))
    manual = np.exp(logp / 2.5)
    assert np.allclose(flat, manual / manual.sum(axis=1, keepdims=True))
    for other in (flat, sharp):
        assert np.array_equal(other.argmax(axis=1), as_stored.argmax(axis=1)) and np.allclose(other.sum(axis=1), 1)
    assert (flat.max(axis=1) < as_stored.max(axis=1)).all() and (sharp.max(axis=1) > as_stored.max(axis=1)).all()
    pair = [logp, logp[::-1]]
    assert np.allclose(fusion.mean_of_probabilities(pair, [1.0, 1.0]), fusion.mean_of_probabilities(pair))
    assert np.allclose(fusion.mean_of_log_probabilities(pair, [1.0, 1.0]), fusion.mean_of_log_probabilities(pair))
    assert np.allclose(fusion.mean_of_probabilities(pair, [2.5, 0.4]),
                       (fusion.probabilities(pair[0], 2.5) + fusion.probabilities(pair[1], 0.4)) / 2)
    geometric = np.sqrt(fusion.probabilities(pair[0], 2.5) * fusion.probabilities(pair[1], 0.4))
    assert np.allclose(fusion.mean_of_log_probabilities(pair, [2.5, 0.4]), geometric / geometric.sum(axis=1, keepdims=True))
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="positive"):
            fusion.probabilities(logp, bad)
    with pytest.raises(ValueError, match="temperatures for 2 experts"):
        fusion.mean_of_probabilities(pair, [1.0])


# ---------------------------------------------------------------------------- the script

def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["eval_fusion.py", *map(str, argv)])
    return _common.run_masked(eval_fusion.main)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three synthetic router_dev scans and two experts that are each right where the other is wrong.

        true class     spunet says            cenet says
        road           road                   road
        building       building               road (0.6), building 0.3
        vegetation     building (0.9)         vegetation (0.6), building 0.05

    Returns (tmp, the train ids of all points of the three scans).
    """
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    synthetic.write_tree(tmp_path / "data", {6: FRAMES})
    says = {"spunet": {ROAD: {ROAD: 0.9}, BUILDING: {BUILDING: 0.9}, VEGETATION: {BUILDING: 0.9, VEGETATION: 0.1}},
            "cenet": {ROAD: {ROAD: 0.9}, BUILDING: {ROAD: 0.6, BUILDING: 0.3},
                      VEGETATION: {VEGETATION: 0.6, BUILDING: 0.05, ROAD: 0.35}}}
    targets = []
    for frame in FRAMES:
        scan = dumps.scan_path(tmp_path / "data", 6, frame)
        raw = np.fromfile(str(scan).replace("velodyne", "labels").replace(".bin", ".label"), dtype="<u4")
        target = metrics.train_ids(compact.map_labels(raw)).astype(np.int64)
        targets.append(target)
        for expert, table in says.items():
            logp = log_of({ROAD: 0.9}, len(target))                        # unlabeled points: anything
            for class_id, distribution in table.items():
                logp[target == class_id] = log_of(distribution, 1)
            dumps.write_frame(tmp_path / "dumps", expert, 6, frame, logp)
    return tmp_path, np.concatenate(targets)


def args(tmp):
    return ("--role", "router_dev", "--dumps", tmp / "dumps", "--data-root", tmp / "data", "--frames-per-role", 3)


def test_the_scores_match_the_hand_computed_ones(world, monkeypatch, capsys):
    tmp, target = world
    assert run(monkeypatch, *args(tmp)) == 0
    out = capsys.readouterr().out
    report = json.loads((tmp / "results" / "eval" / "fusion_router_dev_sample.json").read_text())
    scored = target[target != 255]
    road, building, vegetation = (int((scored == c).sum()) for c in (ROAD, BUILDING, VEGETATION))
    assert road and building and vegetation and report["frames"] == 3 and report["sample_only"] is True
    method = report["methods"]
    assert all(m["points"] == len(scored) for m in method.values())

    # spunet takes vegetation for building; cenet takes building for road
    spunet = (1 + building / (building + vegetation) + 0) / 3
    cenet = (road / (road + building) + 0 + 1) / 3
    assert method["spunet"]["miou"] == pytest.approx(spunet) and method["cenet"]["miou"] == pytest.approx(cenet)
    assert method["spunet"]["iou"]["vegetation"] == 0.0 and method["cenet"]["iou"]["building"] == 0.0
    # the mean of probabilities follows the surer expert on vegetation, so it makes spunet's mistake
    assert method["mean_prob"]["miou"] == pytest.approx(spunet)
    assert method["mean_prob"]["accuracy"] == pytest.approx((road + building) / len(scored))
    # the mean of log-probabilities, the oracle and "either right" get every point
    for name in ("mean_logprob", "oracle", "either_right"):
        assert method[name]["miou"] == 1.0 and method[name]["accuracy"] == 1.0
    assert "ece" in method["mean_logprob"] and "ece" not in method["oracle"]   # ceilings have no distribution

    table = np.array(report["outcomes"]["per_range_bin"])
    assert report["outcomes"]["columns"] == ["both right", "only spunet right", "only cenet right", "both wrong",
                                             "predictions differ"]
    assert table.sum(axis=0).tolist() == [road, building, vegetation, 0, building + vegetation]
    assert table[:, :4].sum(axis=1).tolist() == [b["points"] for b in method["spunet"]["range_bins"]]

    best = "spunet" if spunet >= cenet else "cenet"
    gate = report["gate1"]
    assert gate["best_single"] == best and gate["best_single_miou"] == pytest.approx(max(spunet, cenet))
    assert gate["oracle_minus_best_single"] == pytest.approx(1 - max(spunet, cenet))
    assert gate["mean_logprob_gap_closed"] == pytest.approx(1.0)
    assert gate["mean_prob_minus_best_single"] == pytest.approx(spunet - max(spunet, cenet))
    assert report["temperatures"] == {"spunet": 1.0, "cenet": 1.0}

    assert "A SAMPLE of the split" in out and "they are ceilings, not methods" in out
    assert f"best single expert: {best}, {100 * max(spunet, cenet):.1f}% mIoU" in out
    assert f"oracle - best single expert: {100 * (1 - max(spunet, cenet)):+.1f} mIoU points" in out
    assert "(100% of the way to the oracle)" in out and "the one-seed stacking run" in out
    assert "mean of probabilities - best single expert" in out and "(no gain over the best single expert)" in out
    assert "of unknown source" in out and out.isascii()                    # readable on any console


def test_missing_outputs_and_the_final_split_are_refused(world, monkeypatch, capsys):
    tmp, _ = world
    dumps.frame_path(tmp / "dumps", "cenet", 6, 550).unlink()
    assert run(monkeypatch, *args(tmp)) == 1
    assert "1 of 3 frames of router_dev have no cenet output" in capsys.readouterr().out
    with pytest.raises(SystemExit):                                           # final_eval is not a choice of this script
        run(monkeypatch, "--role", "final_eval")
    assert not (tmp / "results" / "eval").exists()


def test_outputs_of_different_lengths_are_refused(world, monkeypatch, capsys):
    tmp, _ = world
    path = dumps.frame_path(tmp / "dumps", "cenet", 6, 550)
    np.save(path, np.load(path)[:-1])
    assert run(monkeypatch, *args(tmp)) == 1
    assert "06/000550" in capsys.readouterr().out


# ---------------------------------------------------------------------------- the script with temperatures

SHA = {"spunet": "ab" * 32, "cenet": "cd" * 32}


def temperatures_file(tmp, spunet: float, cenet: float, **changes):
    """A file like the one scripts/fit_temperatures.py writes."""
    experts = {name: {"temperature": value, "nll_before": 1.0, "nll_after": 0.9, "points": 10, "evaluations": 5,
                      "source": {"untrained": False, "checkpoint_sha256": SHA[name], "epoch": 1}}
               for name, value in (("spunet", spunet), ("cenet", cenet))}
    experts.update(changes.pop("experts", {}))
    path = tmp / "temperatures.json"
    path.write_text(json.dumps({"role": "router_train", "frames": 2792, "sample_only": False, "experts": experts, **changes}))
    return path


def test_temperatures_change_the_averages_but_no_single_expert(world, monkeypatch, capsys):
    tmp, target = world
    for expert, sha in SHA.items():
        assert dumps.claim(tmp / "dumps", expert, {"untrained": False, "checkpoint_sha256": sha, "epoch": 1}) is None
    assert run(monkeypatch, *args(tmp)) == 0
    plain = json.loads((tmp / "results" / "eval" / "fusion_router_dev_sample.json").read_text())
    capsys.readouterr()

    # spunet made much less sure: on vegetation its wrong "building" no longer outweighs cenet's "vegetation"
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures_file(tmp, spunet=5.0, cenet=1.0)) == 0
    out = capsys.readouterr().out
    scaled = json.loads((tmp / "results" / "eval" / "fusion_router_dev_temperatures_sample.json").read_text())
    assert scaled["temperatures"] == {"spunet": 5.0, "cenet": 1.0} and scaled["temperatures_from_a_sample_fit"] is False
    assert "temperatures: spunet 5.0000, cenet 1.0000 (fitted on router_train)" in out
    for expert in ("spunet", "cenet"):                                     # the most likely class never changes
        assert scaled["methods"][expert]["iou"] == plain["methods"][expert]["iou"]
        assert scaled["methods"][expert]["accuracy"] == plain["methods"][expert]["accuracy"]
    assert scaled["methods"]["spunet"]["nll"] != pytest.approx(plain["methods"]["spunet"]["nll"], rel=0.05)
    assert scaled["methods"]["cenet"]["nll"] == pytest.approx(plain["methods"]["cenet"]["nll"])
    assert plain["methods"]["mean_prob"]["miou"] < 1.0 and scaled["methods"]["mean_prob"]["miou"] == 1.0
    assert json.loads((tmp / "results" / "eval" / "fusion_router_dev_sample.json").read_text()) == plain   # kept apart


def test_temperatures_of_another_checkpoint_are_refused(world, monkeypatch, capsys):
    tmp, _ = world
    path = temperatures_file(tmp, spunet=1.2, cenet=0.9)
    assert run(monkeypatch, *args(tmp), "--temperatures", path) == 1         # the outputs name no checkpoint at all
    assert "was fitted for checkpoint abababababab" in capsys.readouterr().out
    for expert, sha in SHA.items():
        assert dumps.claim(tmp / "dumps", expert, {"untrained": False, "checkpoint_sha256": sha, "epoch": 1}) is None
    other = {"cenet": {"temperature": 0.9, "source": {"checkpoint_sha256": "ef" * 32}}}
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures_file(tmp, 1.2, 0.9, experts=other)) == 1
    out = capsys.readouterr().out
    assert "the temperature of cenet" in out and "efefefefefef" in out and "cdcdcdcdcdcd" in out
    assert not (tmp / "results" / "eval").exists()
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures_file(tmp, 1.2, 0.9, sample_only=True)) == 0
    assert "(from a SAMPLE fit, not the fitted ones)" in capsys.readouterr().out
