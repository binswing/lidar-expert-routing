"""The GPU sums of the metrics (eval/accumulate.py) and the single evaluation on final_eval (scripts/final_eval.py):
docs/PLAN.md §4 rule 6, §6, §9, §10. Made-up data only.

The end-to-end tests score the made-up world's router_dev scans as if they were final_eval. That makes every
method's final_eval scores checkable against its stored router_dev scores, and every calibrated NLL against the NLL
its calibrator was fitted to: the same scans must give the same numbers.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import fusion_world  # noqa: E402  (tests/fusion_world.py)
import test_calibration as tc  # noqa: E402  (tests/test_calibration.py: the made-up world of the calibrators)
from eval import metrics  # noqa: E402
from eval.accumulate import Accumulator  # noqa: E402
from protocol import splits  # noqa: E402
from router import calibration, runs  # noqa: E402
from scripts import fit_calibration, final_eval, gate2, train_stacking  # noqa: E402

C = fusion_world.C


# ---------------------------------------------------------------------------- eval/accumulate.py

def compare(x, y, path=""):
    if isinstance(x, dict):
        assert x.keys() == y.keys(), path
        for key in x:
            compare(x[key], y[key], f"{path}/{key}")
    elif isinstance(x, list):
        assert len(x) == len(y), path
        for i, (u, v) in enumerate(zip(x, y)):
            compare(u, v, f"{path}[{i}]")
    elif isinstance(x, float):
        assert abs(x - y) <= 1e-12 * max(1.0, abs(x)), (path, x, y)
    else:
        assert x == y, (path, x, y)


def test_the_sums_on_the_device_give_the_metrics_of_the_evaluator():
    rng = np.random.default_rng(0)
    cfg = metrics.load_config()
    evaluator, accumulator = metrics.Evaluator(per_frame=True), Accumulator("cpu", per_frame=True)
    oracle_evaluator, oracle_accumulator = metrics.Evaluator(), Accumulator("cpu")
    for frame in range(5):
        n = 3_000
        xyz = rng.normal(0, 20, (n, 3)).astype(np.float32)
        target = rng.integers(0, C, n)
        target[target == 7] = 8                                      # a class with no point: n/a
        logits = rng.normal(0, 3, (n, C))
        prob = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        prob[:4] = 1.0 / C                                           # ties: the first class wins in both
        prob[4] = np.eye(C)[target[4]]                               # sure and right
        prob[5] = np.eye(C)[(target[5] + 1) % C]                     # sure and wrong: p of the truth 0, NLL clamped
        evaluator.add(target, xyz, prob=prob, group=8)
        range_bin = torch.from_numpy(metrics.range_bin(xyz, cfg["range_bins"]))
        accumulator.add(torch.from_numpy(target), range_bin, prob=torch.from_numpy(prob), group=8)
        pred = rng.integers(0, C, n)
        oracle_evaluator.add(target, xyz, pred=pred)
        oracle_accumulator.add(torch.from_numpy(target), range_bin, pred=torch.from_numpy(pred))
    ours = accumulator.evaluator()
    compare(evaluator.summary(), ours.summary())
    compare(oracle_evaluator.summary(), oracle_accumulator.evaluator().summary())
    assert all(np.array_equal(a, b) for a, b in zip(evaluator.per_frame, ours.per_frame)) and ours.groups == [8] * 5
    by_bin = accumulator.calibration_by_bin()
    rng = np.random.default_rng(0)                                   # the same frames again, one range bin at a time
    per_bin = [metrics.Evaluator() for _ in by_bin]
    for frame in range(5):
        n = 3_000
        xyz = rng.normal(0, 20, (n, 3)).astype(np.float32)
        target = rng.integers(0, C, n)
        target[target == 7] = 8
        logits = rng.normal(0, 3, (n, C))
        prob = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        prob[:4] = 1.0 / C
        prob[4] = np.eye(C)[target[4]]
        prob[5] = np.eye(C)[(target[5] + 1) % C]
        rng.integers(0, C, n)                                        # the oracle's labels, drawn above
        bins = metrics.range_bin(xyz, cfg["range_bins"])
        for b, ev in enumerate(per_bin):
            if (bins == b).any():
                ev.add(target[bins == b], xyz[bins == b], prob=prob[bins == b])
    for row, ev in zip(by_bin, per_bin):
        expected = ev.summary()
        assert row["points"] == expected["points"] and row["ece"] == pytest.approx(expected["ece"], rel=1e-12)
        assert row["nll"] == pytest.approx(expected["nll"], rel=1e-12) and row["brier"] == pytest.approx(expected["brier"], rel=1e-12)
    assert sum(row["points"] for row in by_bin) == evaluator.summary()["points"]
    assert sum(row["nll"] * row["points"] for row in by_bin) / sum(row["points"] for row in by_bin) == \
        pytest.approx(evaluator.summary()["nll"], rel=1e-12)
    with pytest.raises(ValueError, match="exactly one of prob and pred"):
        accumulator.add(torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64))
    with pytest.raises(ValueError, match="labelled points only"):
        accumulator.add(torch.tensor([255]), torch.zeros(1, dtype=torch.int64), prob=torch.full((1, C), 1.0 / C))


# ---------------------------------------------------------------------------- scripts/final_eval.py

KEYS = ["spunet", "cenet", "mean_prob-T1", "mean_prob-Tk", "mean_logprob-T1", "mean_logprob-Tk", "class_weights",
        "global_weights", "stacking-seed0", "stacking_residual-seed0", "amvnet-seed0", "router-lambda1-tau1-seed0"]
GATE2 = {"choices": {"router": {"lambda_route": 1.0, "tau": 1.0},
                     "stacking": {"method": "stacking", "baseline": "baseline 6"},
                     "best_baseline": {"label": "baseline 2, mean of probabilities, T = 1",
                                       "source": {"variant": "as-stored", "method": "mean_prob"}}}}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The made-up world after Gate 2 and the calibration fits, seed 0 of every learned method; its router_dev scans
    stand in for final_eval. Returns (tmp, repo, uploads, the arguments of final_eval, the monkeypatch)."""
    patch = pytest.MonkeyPatch()
    tmp = tmp_path_factory.mktemp("final_eval")
    names, uploads, common = fusion_world.build(tmp, patch, tc.expert_too_sure)

    class NoCapture:      # stored_world empties capsys; here nothing is captured
        def readouterr(self):
            return None

    tmp, repo, uploads, arguments = tc.stored_world((tmp, names, uploads, common), patch, NoCapture())
    real = fusion_world.make_real(tmp, patch, names, common)
    assert tc.call(patch, train_stacking, "train_stacking.py", "--method", "stacking_residual", *real, "--epochs", 1) == 0
    (repo / gate2.STORED).write_text(json.dumps(GATE2))
    assert tc.call(patch, fit_calibration, "fit_calibration.py", *arguments, "--methods", *KEYS) == 0
    patch.setattr(splits, "frames", lambda role: tuple(names["router_dev" if role == "final_eval" else role]))
    patch.setattr(final_eval, "COST_WARMUP", 1)
    patch.setattr(final_eval, "COST_FRAMES", 2)
    yield tmp, repo, uploads, (*arguments, "--seeds", 0), patch
    patch.undo()


def run(patch, *argv) -> int:
    return tc.call(patch, final_eval, "final_eval.py", *argv)


def test_what_was_not_fixed_before_final_eval_is_refused(world, capsys):
    tmp, repo, uploads, arguments, patch = world
    count = len(uploads)
    record_path = repo / fit_calibration.stored_path("amvnet-seed0")
    record = record_path.read_text()
    changed = json.loads(record)
    changed["recipe"]["run_recipe_sha256"] = "3" * 64                  # calibrators fitted for another run
    record_path.write_text(json.dumps(changed))
    assert run(patch, *arguments) == 1
    assert "was not fitted on router_dev for the method in use (different: ['run_recipe_sha256'])" in capsys.readouterr().out
    record_path.unlink()                                               # no calibrators at all
    assert run(patch, *arguments) == 1
    assert "router/calibration/amvnet-seed0.json is not in the checkpoint repo" in capsys.readouterr().out
    record_path.write_text(record)
    gate = (repo / gate2.STORED).read_text()
    (repo / gate2.STORED).unlink()
    assert run(patch, *arguments) == 1 and "holds no Gate 2 result" in capsys.readouterr().out
    (repo / gate2.STORED).write_text(gate)
    (tmp / "dumps" / "spunet" / "sequences").rename(tmp / "dumps" / "spunet" / "moved")
    assert run(patch, *arguments) == 1
    assert "lack an expert output" in capsys.readouterr().out
    (tmp / "dumps" / "spunet" / "moved").rename(tmp / "dumps" / "spunet" / "sequences")
    assert run(patch, "--table") == 1 and "final_eval is not scored yet" in capsys.readouterr().out
    assert len(uploads) == count and not (repo / final_eval.SCORES).exists()


def test_final_eval_is_scored_once_with_the_methods_as_they_were_scored_and_calibrated(world, capsys):
    tmp, repo, uploads, arguments, patch = world
    count = len(uploads)
    assert run(patch, *arguments) == 0
    out = capsys.readouterr().out
    assert len(uploads) == count + 1 and uploads[-1] == ("checkpoints", sorted([final_eval.SCORES, final_eval.CONFUSIONS]))
    stored_marker = out.index("=== final_eval: the scores are stored in the checkpoint repo")
    assert "mIoU" not in out[:stored_marker] and "ECE" not in out[:stored_marker]   # nothing about scores before storing
    assert out.isascii()
    scores = json.loads((repo / final_eval.SCORES).read_text())
    assert scores["frames"] == 3 and scores["seeds"] == [0] and set(scores["methods"]) == set(KEYS)

    # the same scans give the same numbers: every method's router_dev scores, and every calibrator's fitted NLL
    fused = {variant: json.loads((repo / runs.fusion_report_path(variant)).read_text())["methods"]
             for variant in ("as-stored", "temperatures")}
    for key, entry in scores["methods"].items():
        if entry["family"] == "fixed":
            variant = "as-stored" if key in ("spunet", "cenet") or key.endswith("-T1") else "temperatures"
            stored = fused[variant][key.rsplit("-T", 1)[0]]
        else:
            stored = json.loads((repo / runs.report_path(key)).read_text())["dev"]
        for name in ("miou", "accuracy", "miou_seen_classes"):
            assert entry["scores"][name] == stored[name], (key, name)
        assert entry["scores"]["iou"] == stored["iou"], key
        assert entry["scores"]["nll"] == pytest.approx(stored["nll"], rel=1e-9) and \
            entry["scores"]["ece"] == pytest.approx(stored["ece"], rel=1e-9, abs=1e-12), key
        fits = json.loads((repo / fit_calibration.stored_path(key)).read_text())["calibrators"]
        for kind in calibration.KINDS:
            assert entry["calibrated"][kind]["nll"] == pytest.approx(fits[kind]["nll_fitted"], rel=1e-9), (key, kind)
            assert entry["calibrated"][kind]["most_likely_class_changed"] == 0, (key, kind)
            by_bin = entry["calibrated"][kind]["by_bin"]
            assert sum(row["points"] for row in by_bin) == entry["scores"]["points"]
    ceilings = json.loads((repo / runs.fusion_report_path("as-stored")).read_text())["methods"]
    assert scores["ceilings"]["oracle"]["miou"] == ceilings["oracle"]["miou"]
    assert scores["ceilings"]["either_right"]["miou"] == ceilings["either_right"]["miou"]
    route = scores["routing"]["router-lambda1-tau1-seed0"]
    stored_route = json.loads((repo / runs.report_path("router-lambda1-tau1-seed0")).read_text())["routing"]
    assert route["mean_weight"]["spunet"] == pytest.approx(stored_route["mean_weight"]["spunet"], rel=1e-9)
    cells = np.array(route["per_class_range_bin"]["points"])
    assert cells.sum() == scores["methods"]["router-lambda1-tau1-seed0"]["scores"]["points"]
    weights = np.array(route["per_class_range_bin"]["mean_weight_first_expert"], dtype=float)
    assert np.nansum(weights * cells) / cells.sum() == pytest.approx(route["mean_weight"]["spunet"], rel=1e-9)

    with np.load(repo / final_eval.CONFUSIONS) as stored:
        assert set(stored.files) == {*KEYS, "oracle", "groups"} and stored["router-lambda1-tau1-seed0"].shape == (3, C, C)
        assert stored["groups"].tolist() == [6, 6, 6]

    # the rules of section 6 with the methods of Gate 2, one seed here: ranges 0
    result = json.loads((tmp / "results" / "final_eval" / "result.json").read_text())
    router_miou = scores["methods"]["router-lambda1-tau1-seed0"]["scores"]["miou"]
    stacking_miou = scores["methods"]["stacking-seed0"]["scores"]["miou"]
    best_miou = scores["methods"]["mean_prob-T1"]["scores"]["miou"]
    assert result["primary_rule"]["difference"] == pytest.approx(router_miou - stacking_miou, abs=1e-15)
    assert result["second_comparison"]["difference"] == pytest.approx(router_miou - best_miou, abs=1e-15)
    assert result["primary_rule"]["holds"] == (router_miou > stacking_miou)
    assert result["bootstrap"]["router_minus_stacking"]["difference"] == pytest.approx(router_miou - stacking_miou, abs=1e-12)
    assert result["bootstrap"]["router_minus_best_baseline"]["difference"] == pytest.approx(router_miou - best_miou, abs=1e-12)
    gap = result["gap_closed"]
    single = max(scores["methods"][e]["scores"]["miou"] for e in ("spunet", "cenet"))
    assert gap["best_single_miou"] == single and gap["oracle_miou"] == scores["ceilings"]["oracle"]["miou"]
    label = scores["methods"]["router-lambda1-tau1-seed0"]["label"].rsplit(", seed ", 1)[0]
    assert gap["methods"][label] == pytest.approx((router_miou - single) / (gap["oracle_miou"] - single))

    cost = scores["cost"]["methods"]
    assert {k: c["parameters"] for k, c in cost.items()} == {"router-lambda1-tau1-seed0": 5_186, "stacking-seed0": 25_619,
                                                             "stacking_residual-seed0": 25_619, "amvnet-seed0": 8_881,
                                                             "mean_prob-T1": 0}
    assert all(c["seconds_median"] > 0 and c["scans_timed"] == 2 for c in cost.values())
    for text in ("primary rule, router - stacking:", "second comparison, router - best baseline:", "RQ3: mIoU per range bin",
                 "RQ3: the router's mean weight on spunet", "RQ4: calibration", "RQ6: cost on",
                 "most likely class: kept at every point by every calibrator"):
        assert text in out, text

    # scored once: a second call refuses and stores nothing; --table prints the same result from the stored scores
    assert run(patch, *arguments) == 1
    assert "final_eval was scored once already" in capsys.readouterr().out and len(uploads) == count + 1
    assert run(patch, "--table") == 0
    again = capsys.readouterr().out
    assert again[again.index("\n=== final_eval (sequence 08"):] == out[out.index("\n=== final_eval (sequence 08"):]


def test_the_oracle_takes_the_experts_as_stored_whatever_the_temperatures(monkeypatch, tmp_path):
    """Gap closed uses the oracle at T = 1 (as at Gate 2); a scan whose oracle changes with the temperatures shows
    which one the reading threads compute."""
    rng = np.random.default_rng(3)
    n = 2_000
    target = rng.integers(0, C, n).astype(np.uint8)
    logps = [torch.log_softmax(torch.from_numpy(rng.normal(0, 3, (n, C))), dim=1).numpy().astype(np.float16)
             for _ in range(2)]
    frame = final_eval.data.Frame(8, 0, rng.normal(0, 20, (n, 3)).astype(np.float32), np.zeros(n, np.float32), target,
                                  logps, np.zeros(n, dtype=bool))
    monkeypatch.setattr(final_eval.data, "load_frame", lambda *args: frame)
    scale = [3.0, 0.3]
    as_stored = np.stack([final_eval.fusion.probabilities(logp) for logp in logps])
    tempered = np.stack([final_eval.fusion.probabilities(logp, t) for logp, t in zip(logps, scale)])
    expected = metrics.oracle_prediction(as_stored, target.astype(np.int64))
    assert (metrics.oracle_prediction(tempered, target.astype(np.int64)) != expected).any()   # the scan tells them apart
    args = type("Args", (), {"dumps": tmp_path, "data_root": tmp_path})()
    loaded = final_eval.frame_loader(args, {}, scale)("08/000000")
    assert np.array_equal(loaded.ceilings["oracle"], expected)
    assert np.array_equal(loaded.ceilings["either_right"], metrics.either_right_prediction(as_stored, target.astype(np.int64)))


def test_the_reliability_data_pools_the_seeds_of_the_stored_scores(world, capsys):
    tmp, repo, uploads, arguments, patch = world
    if not (repo / final_eval.SCORES).exists():          # run alone: score first
        assert run(patch, *arguments) == 0
    count = len(uploads)
    capsys.readouterr()
    assert run(patch, "--reliability") == 0
    out = capsys.readouterr().out
    assert len(uploads) == count and "=== reliability on final_eval" in out and out.isascii()
    scores = json.loads((repo / final_eval.SCORES).read_text())
    rows = [line.split(" | ") for line in out.splitlines() if line.count(" | ") == 4 and not line.startswith("method |")]
    assert len(rows) == 12 * 4                            # every method of the made-up world (one seed), 4 variants
    by = {(label, variant): (points, confidence, accuracy) for label, variant, points, confidence, accuracy in rows}
    router = scores["methods"]["router-lambda1-tau1-seed0"]
    label = router["label"].rsplit(", seed ", 1)[0]
    for variant, stored in (("as is", router["scores"]["reliability"]),
                            ("calibration head", router["calibrated"]["head"]["reliability"])):
        points, confidence, accuracy = (part.split() for part in by[(label, variant)])
        assert [int(p) for p in points] == stored["bin_points"] and sum(map(int, points)) == router["scores"]["points"]
        for ours, theirs in ((confidence, stored["bin_confidence"]), (accuracy, stored["bin_accuracy"])):
            assert [None if v == "-" else float(v) for v in ours] == \
                [None if v is None else round(v, 4) for v in theirs], variant


def test_pooling_two_seeds_weights_each_bin_by_its_points():
    bins = metrics.load_config()["ece_bins"]

    def reliability(points, confidence, accuracy):
        return {"bin_points": points + [0] * (bins - 2), "bin_confidence": confidence + [None] * (bins - 2),
                "bin_accuracy": accuracy + [None] * (bins - 2)}

    seeds = {0: reliability([10, 0], [0.5, None], [0.4, None]), 1: reliability([30, 5], [0.7, 0.2], [0.8, 0.0])}
    method_list, entries = [], {}
    for seed, rel in seeds.items():
        key = f"router-lambda1-tau1-seed{seed}"
        method_list.append({"key": key, "label": f"router, seed {seed}", "family": "router", "name": key, "variant": None,
                            "seed": seed})
        entries[key] = {"scores": {"reliability": rel}, "calibrated": {kind: {"reliability": rel} for kind in calibration.KINDS}}
    lines = final_eval.reliability_lines({"method_list": method_list, "methods": entries})
    label, variant, points, confidence, accuracy = lines[2].split(" | ")
    assert (label, variant) == ("router", "as is") and len(lines) == 2 + 4
    assert points.split()[:3] == ["40", "5", "0"]
    assert confidence.split()[:3] == [f"{(10 * 0.5 + 30 * 0.7) / 40:.4f}", "0.2000", "-"]
    assert accuracy.split()[:3] == [f"{(10 * 0.4 + 30 * 0.8) / 40:.4f}", "0.0000", "-"]
