"""The calibrators (router/calibration.py), every method as one function of a scan (router/methods.py) and the job
that fits the calibrators on router_dev (scripts/fit_calibration.py): docs/PLAN.md §7, §8 baseline 8, §9. Made-up
data only."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import fusion_world  # noqa: E402  (tests/fusion_world.py)
from eval import metrics  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from router import calibration, data, fusion, methods, runs, temperature  # noqa: E402
from scripts import _common, eval_fusion, fit_calibration, gate2, train_amvnet, train_router, train_stacking  # noqa: E402

C = fusion_world.C
EPS = 1e-12


def made_up(m: int = 20_000, seed: int = 0, temperature_of=None):
    """Labels drawn from softmax(z) and a method that reports softmax(z * T(r)): too sure by T(r).
    Returns (log_p, target, range_m, density, the true temperature of every point)."""
    generator = torch.Generator().manual_seed(seed)
    z = torch.randn(m, C, generator=generator, dtype=torch.float64) * 3
    target = torch.multinomial(torch.softmax(z, dim=1), 1, generator=generator).squeeze(1)
    range_m = torch.rand(m, generator=generator, dtype=torch.float64) * 49 + 1
    density = torch.rand(m, generator=generator, dtype=torch.float64) * 6 + 0.7
    true = temperature_of(range_m, density) if temperature_of is not None else torch.full((m,), 2.5, dtype=torch.float64)
    return torch.log_softmax(z * true.unsqueeze(1), dim=1), target, range_m, density, true


# ---------------------------------------------------------------------------- router/calibration.py

def rule_stop(rounds: list) -> int | None:
    """Where the stopping rule of router/calibration.py ends a fit, worked out again from the rounds it recorded
    (iterations, evaluations, NLL after each round); None if the rule never ends it."""
    anchor = rounds[0]
    for iterations, _, nll in rounds[1:]:
        if iterations - anchor[0] >= calibration.ROUND:
            if anchor[2] - nll < calibration.ROUND_GAIN:
                return iterations
            anchor = (iterations, None, nll)
    return None


def stops_where_the_rule_says(fit: dict) -> bool:
    """How LBFGS goes differs from machine to machine (molab stopped where the laptop went on), so a test checks only
    what holds on any of them: the fit ends where the rule says, or earlier for its own reasons, and says why."""
    stop = rule_stop(fit["rounds"])
    if fit["stopped"] == "cap":
        return stop is None and fit["iterations"] == fit["max_iterations"] and fit["reached_cap"]
    if fit["stopped"] == "its own tolerances":
        return stop is None or stop == fit["iterations"]
    return fit["stopped"].endswith(f"lowered the NLL by less than {calibration.ROUND_GAIN:g}") and stop == fit["iterations"]

def test_every_calibrator_keeps_the_most_likely_class_and_gives_distributions():
    log_p, _, range_m, density, _ = made_up(2_000)
    range_m = torch.cat([range_m, torch.tensor([0.0, 0.3, 200.0], dtype=torch.float64)])   # also far outside the data
    density = torch.cat([density, torch.tensor([0.69, 12.0, 0.0], dtype=torch.float64)])
    log_p = torch.cat([log_p, log_p[:3]])
    models = {"global": calibration.from_dict({"kind": "global", "temperature": 3.7}),
              "depts": calibration.from_dict({"kind": "depts", "threshold": 0.3, "t1": 1.2, "t2": 0.8, "k": -0.05, "b": 1.0}),
              "head": calibration.build("head", range_m, density)}
    with torch.no_grad():   # a head that does something: weights drawn at random
        for parameter in models["head"].parameters():
            parameter.copy_(torch.randn_like(parameter) * 3)
    for kind, model in models.items():
        out = calibration.apply(model, log_p, range_m, density)
        t = model.temperature(range_m, density, calibration.entropy(log_p)).detach()
        assert torch.equal(out.argmax(dim=1), log_p.argmax(dim=1)), kind
        assert float((out.exp().sum(dim=1) - 1).abs().max()) < 1e-12, kind
        assert float(t.min()) >= (calibration.FLOOR if kind != "global" else 0) and float(t.min()) > 0, kind
    # DeptS with k < 0 reaches the floor far away (where k r + b < 0), which turns no class round
    t = models["depts"].temperature(range_m, density, calibration.entropy(log_p)).detach()
    assert float(t[-1]) == calibration.FLOOR and float(t.min()) == calibration.FLOOR


def test_the_global_temperature_is_the_one_of_router_temperature():
    log_p, target, range_m, density, _ = made_up()
    fitted = calibration.fit("global", log_p, target, range_m, density, EPS)
    ours = fitted["parameters"]["temperature"]
    assert ours == pytest.approx(temperature.fit(log_p, target)["temperature"], rel=1e-6)
    assert ours == pytest.approx(2.5, abs=0.15) and fitted["stopped"] == "its own tolerances"
    assert fitted["nll_start"] == pytest.approx(calibration.mean_nll(None, log_p, target, range_m, density, EPS))
    assert fitted["nll_fitted"] < fitted["nll_start"] and not fitted["reached_cap"]


def calib3d_depts_eval(logits, gt, xyz, t1, t2, k, b, threshold):
    """`Depth_Aware_Scaling.forward` of Calib3D's calib_model.py in eval mode (commit 88b73ec), written out.
    It returns the points with low entropy first, then the others."""
    prob = torch.softmax(logits, dim=-1)
    score = torch.sum(-prob * torch.log(prob), dim=-1)
    cond_ind = score < threshold
    depth = torch.norm(xyz, p=2, dim=1)
    depth_coff = k * depth + b
    first = logits[cond_ind] / (t1 * depth_coff[cond_ind].unsqueeze(dim=-1))
    second = logits[~cond_ind] / (t2 * depth_coff[~cond_ind].unsqueeze(dim=-1))
    return torch.cat((first, second), 0), torch.cat((gt[cond_ind], gt[~cond_ind]), 0), cond_ind


def test_depts_is_the_form_of_calib3d_with_its_start_values():
    assert calibration.DEPTS_START == {"t1": 1.0, "t2": 0.9, "k": 0.1, "b": 0.0} and calibration.DEPTS_THRESHOLD == 0.3
    generator = torch.Generator().manual_seed(1)
    logits = torch.randn(3_000, C, generator=generator, dtype=torch.float64) * torch.rand(3_000, 1, generator=generator,
                                                                                         dtype=torch.float64) * 12
    gt = torch.randint(0, C, (3_000,), generator=generator)
    xyz = torch.randn(3_000, 3, generator=generator, dtype=torch.float64) * 15
    range_m = torch.from_numpy(metrics.point_range(xyz.numpy()))
    log_p = torch.log_softmax(logits, dim=1)
    for values in ({"t1": 1.3, "t2": 0.7, "k": 0.05, "b": 0.4}, calibration.DEPTS_START):
        model = calibration.from_dict({"kind": "depts", "threshold": 0.3, **values})
        theirs, their_gt, low = calib3d_depts_eval(logits, gt, xyz, *(values[n] for n in ("t1", "t2", "k", "b")), 0.3)
        order = torch.cat([torch.nonzero(low).flatten(), torch.nonzero(~low).flatten()])
        ours = calibration.apply(model, log_p, range_m, torch.zeros_like(range_m))
        assert torch.equal(their_gt, gt[order]) and 0 < int(low.sum()) < len(low)
        bare = (torch.where(low, values["t1"], values["t2"]) * (values["k"] * range_m + values["b"]))
        same = bare[order] >= calibration.FLOOR            # where our floor does not act, the two are the same
        assert int(same.sum()) > len(same) - 10
        assert float((torch.log_softmax(theirs, dim=1) - ours[order])[same].abs().max()) < 1e-10


def test_depts_and_the_head_learn_a_temperature_that_grows_with_range():
    log_p, target, range_m, density, true = made_up(40_000, temperature_of=lambda r, d: 0.5 + 0.08 * r)
    entropies = calibration.entropy(log_p)
    fitted = {kind: calibration.fit(kind, log_p, target, range_m, density, EPS) for kind in ("global", "depts", "head")}
    for kind in ("depts", "head"):
        t = fitted[kind]["model"].temperature(range_m, density, entropies).detach()
        assert float((t - true).abs().mean()) < (0.05 if kind == "depts" else 0.12), kind
        assert fitted[kind]["nll_fitted"] < fitted["global"]["nll_fitted"] - 0.01, kind
        assert not fitted[kind]["reached_cap"], kind
    near, far = range_m < 10, range_m > 40
    t = fitted["head"]["model"].temperature(range_m, density, entropies).detach()
    assert float(t[far].mean()) > 3 * float(t[near].mean())
    assert all(stops_where_the_rule_says(fitted[kind]) for kind in fitted)
    spread = fitted["depts"]["temperatures"]
    assert spread["at_floor"] == 0 and spread["smallest"] < 1.0 < 4.0 < spread["largest"]
    assert 0 < spread["below_threshold"] < len(target)


def test_the_head_starts_at_one_and_leaves_the_method_as_it_is():
    log_p, target, range_m, density, _ = made_up(500)
    head = calibration.build("head", range_m, density)
    t = head.temperature(range_m, density, calibration.entropy(log_p)).detach()
    assert float((t - 1).abs().max()) < 1e-12
    assert float((calibration.apply(head, log_p, range_m, density) - log_p).abs().max()) < 1e-12
    assert head.mean.tolist() == pytest.approx([float(range_m.mean()), float(density.mean())])
    assert sum(p.numel() for p in head.parameters()) == 65
    torch.manual_seed(123)                                        # whatever the caller's random state,
    first = calibration.build("head", range_m, density)
    torch.manual_seed(456)
    state = torch.get_rng_state()
    again = calibration.build("head", range_m, density)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), again.parameters()))   # drawn from seed 0
    assert torch.equal(torch.get_rng_state(), state)               # and the caller's random state is left as it was


def test_the_nll_of_a_fit_is_the_metric_of_section_9_with_its_clamp():
    log_p, target, range_m, density, _ = made_up(3_000)
    log_p = log_p.clone()
    log_p[0] = torch.log_softmax(torch.full((C,), -1.0, dtype=torch.float64), dim=0)
    log_p[0, target[0]] = -float("inf")                       # p = 0 for the true class: clamped, as in the metric
    log_p[0] = torch.log_softmax(log_p[0], dim=0)
    model = calibration.from_dict({"kind": "depts", "threshold": 0.3, "t1": 1.1, "t2": 1.6, "k": 0.02, "b": 0.5})
    ours = calibration.mean_nll(model, log_p, target, range_m, density, EPS)
    prob = calibration.apply(model, log_p, range_m, density).exp().numpy()
    sums = metrics.calibration_sums(prob, target.numpy(), 15, EPS)
    assert ours == pytest.approx(metrics.nll(sums), rel=1e-12)
    fitted = calibration.fit("head", log_p, target, range_m, density, EPS)   # a class with p = 0 does not break a fit
    assert math.isfinite(fitted["nll_fitted"]) and all(math.isfinite(v) for v in fitted["temperatures"].values())


def test_a_fitted_calibrator_comes_back_from_its_dict():
    log_p, target, range_m, density, _ = made_up(5_000, temperature_of=lambda r, d: 0.6 + 0.05 * r + 0.1 * d)
    entropies = calibration.entropy(log_p)
    for kind in calibration.KINDS:
        fitted = calibration.fit(kind, log_p, target, range_m, density, EPS)
        again = calibration.from_dict(json.loads(json.dumps(fitted["parameters"])))
        assert torch.equal(again.temperature(range_m, density, entropies),
                           fitted["model"].temperature(range_m, density, entropies)), kind
        assert fitted["parameters"]["kind"] == kind


def test_pieces_change_nothing_and_the_cap_is_reported():
    log_p, target, range_m, density, _ = made_up(6_000, temperature_of=lambda r, d: 0.5 + 0.05 * r)
    entropies = calibration.entropy(log_p)
    for kind in ("global", "depts"):   # DeptS's T_j and k, b trade off, so its temperatures are compared
        whole = calibration.fit(kind, log_p, target, range_m, density, EPS, dtype=torch.float64)
        pieces = calibration.fit(kind, log_p, target, range_m, density, EPS, dtype=torch.float64, chunk=997)
        assert torch.allclose(whole["model"].temperature(range_m, density, entropies),
                              pieces["model"].temperature(range_m, density, entropies), rtol=1e-6), kind
        assert pieces["nll_fitted"] == pytest.approx(whole["nll_fitted"], rel=1e-12), kind
    capped = calibration.fit("head", log_p, target, range_m, density, EPS, max_iter=3)
    assert capped["reached_cap"] and capped["stopped"] == "cap" and capped["iterations"] == 3
    # a last round of one iteration gains little, but the gain counts only over 50 or more iterations
    capped = calibration.fit("head", log_p, target, range_m, density, EPS, max_iter=51)
    assert capped["reached_cap"] and capped["iterations"] == 51 and [r[0] for r in capped["rounds"]] == [0, 50, 51]
    assert capped["rounds"][0][2] - capped["rounds"][1][2] > calibration.ROUND_GAIN
    assert stops_where_the_rule_says(calibration.fit("head", log_p, target, range_m, density, EPS))


def test_inputs_that_do_not_fit_are_refused():
    log_p, target, range_m, density, _ = made_up(100)
    with pytest.raises(ValueError, match="labelled points only"):
        calibration.fit("global", log_p, torch.where(target == 0, 255, target), range_m, density, EPS)
    with pytest.raises(ValueError, match="expected log_p"):
        calibration.fit("global", log_p, target, range_m[:-1], density, EPS)
    with pytest.raises(ValueError, match="unknown calibrator"):
        calibration.build("isotonic")
    with pytest.raises(ValueError, match="the points it is fitted on"):
        calibration.build("head")


# ---------------------------------------------------------------------------- router/methods.py

def test_the_methods_are_those_of_the_plan_each_seed_apart():
    keys = [m.key for m in methods.every_method(1.0, 1.0)]
    assert keys == ["spunet", "cenet", "mean_prob-T1", "mean_prob-Tk", "mean_logprob-T1", "mean_logprob-Tk",
                    "class_weights", "global_weights",
                    *[f"{family}-seed{s}" for family in ("stacking", "stacking_residual", "amvnet") for s in (0, 1, 2)],
                    *[f"router-lambda1-tau1-seed{s}" for s in (0, 1, 2)]]
    by_key = {m.key: m for m in methods.every_method(0.5, 0.25)}
    assert by_key["router-lambda0.5-tau0.25-seed1"].name == runs.run_name(0.5, 0.25, 1)
    assert by_key["mean_prob-T1"].variant == "as-stored" and by_key["mean_prob-Tk"].variant == "temperatures"
    assert by_key["spunet"].variant == "as-stored" and by_key["class_weights"].variant == "temperatures"
    assert by_key["mean_prob-T1"].label == "baseline 2, mean of probabilities, T = 1"


def expert_too_sure(expert, target, xyz, rng):
    """Each expert right on most points and far too sure of itself, spunet more so beyond 20 m."""
    far = np.sqrt((xyz.astype(np.float64) ** 2).sum(axis=1)) >= 20
    wrong = rng.random(len(target)) < (np.where(far, 0.4, 0.15) if expert == "spunet" else 0.25)
    labelled = target != 255
    said = np.where(wrong, (target + 3) % C, target)
    logits = rng.normal(0, 1, (len(target), C))
    logits[np.flatnonzero(labelled), said[labelled]] += 9.0
    return logits, ({"lost_pixel": rng.random(len(target)) < 0.2} if expert == "cenet" else {})


@pytest.fixture
def world(tmp_path, monkeypatch):
    names, uploads, common = fusion_world.build(tmp_path, monkeypatch, expert_too_sure)
    return tmp_path, names, uploads, common


def test_the_fixed_methods_are_the_ones_eval_fusion_scores(world):
    tmp, names, _, _ = world
    frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(names["router_dev"][0]))
    keep = frame.target != metrics.IGNORE
    temperatures = fusion_world.T
    scale = [temperatures[e] for e in dumps.EXPERTS]
    weights = {"class_weights": {"weights": {"spunet": [0.7] * C, "cenet": [0.3] * C}},
               "global_weights": {"weights": {"spunet": 0.6, "cenet": 0.4}}}
    expected = {"spunet": fusion.probabilities(frame.logps[0]), "cenet": fusion.probabilities(frame.logps[1]),
                "mean_prob-T1": fusion.mean_of_probabilities(frame.logps),
                "mean_prob-Tk": fusion.mean_of_probabilities(frame.logps, scale),
                "mean_logprob-T1": fusion.mean_of_log_probabilities(frame.logps),
                "mean_logprob-Tk": fusion.mean_of_log_probabilities(frame.logps, scale),
                "class_weights": fusion.class_weighted(frame.logps, [[0.7] * C, [0.3] * C], scale),
                "global_weights": fusion.globally_weighted(frame.logps, [0.6, 0.4], scale)}
    for method in methods.every_method(1.0, 1.0)[:8]:
        predictor = methods.fixed(method, temperatures, weights, "cpu")
        ours = predictor.log_prob(predictor.prepare(frame))
        assert ours.dtype == torch.float64 and ours.shape == (int(keep.sum()), C)
        assert torch.equal(ours, torch.from_numpy(np.log(expected[method.key][keep]))), method.key


# ---------------------------------------------------------------------------- scripts/fit_calibration.py

def call(monkeypatch, module, name, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [name, *map(str, argv)])
    return _common.run_masked(module.main)


WANTED = ["spunet", "mean_prob-T1", "mean_logprob-Tk", "class_weights", "stacking-seed0", "amvnet-seed0",
          "router-lambda1-tau1-seed0"]


def stored_world(world, monkeypatch, capsys):
    """The world as the checkpoint repo holds it after Gate 2: real fitted files, three learned runs, the stored
    results of the methods with fixed weights, and the Gate 2 result. Returns (tmp, repo, uploads, arguments)."""
    tmp, names, uploads, common = world
    common = fusion_world.make_real(tmp, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp, monkeypatch, uploads)
    weights = tmp / "real_weights.json"
    weights.write_text(json.dumps({"sample_only": False, "temperatures": fusion_world.T, "sources": fusion_world.SOURCE,
                                   "class_weights": {"weights": {"spunet": [0.7] * C, "cenet": [0.3] * C}},
                                   "global_weights": {"weights": {"spunet": 0.6, "cenet": 0.4}}}))
    for module, name, extra in ((train_stacking, "train_stacking.py", ("--method", "stacking")),
                                (train_amvnet, "train_amvnet.py", ()),
                                (train_router, "train_router.py", ("--lambda-route", 1, "--tau", 1))):
        assert call(monkeypatch, module, name, *extra, *common, "--epochs", 1) == 0, name
    temperatures, stats = common[common.index("--temperatures") + 1], common[common.index("--feature-stats") + 1]
    paths = ("--dumps", tmp / "dumps", "--data-root", tmp / "data")
    assert call(monkeypatch, eval_fusion, "eval_fusion.py", "--role", "router_dev", *paths, "--store") == 0
    assert call(monkeypatch, eval_fusion, "eval_fusion.py", "--role", "router_dev", *paths, "--temperatures", temperatures,
                "--weights", weights, "--store") == 0
    (repo / gate2.STORED).write_text(json.dumps({"choices": {"router": {"lambda_route": 1.0, "tau": 1.0}}}))
    capsys.readouterr()
    arguments = (*paths, "--temperatures", temperatures, "--feature-stats", stats, "--weights", weights, "--workers", 2)
    return tmp, repo, uploads, arguments


def test_the_job_fits_each_method_as_it_was_scored_stores_it_and_carries_on(world, monkeypatch, capsys):
    tmp, repo, uploads, arguments = stored_world(world, monkeypatch, capsys)
    count = len(uploads)
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", *WANTED) == 0
    out = capsys.readouterr().out
    assert len(uploads) == count + len(WANTED) and out.isascii()
    for key in WANTED:
        record = json.loads((repo / fit_calibration.stored_path(key)).read_text())
        check, fits = record["check"], record["calibrators"]
        assert record["sample_only"] is False and record["frames"] == 3 and record["role"] == "router_dev", key
        assert abs(check["miou"] - check["stored_miou"]) <= fit_calibration.MIOU_TOLERANCE, key
        assert check["nll"] == pytest.approx(check["stored_nll"], rel=1e-5), key
        assert set(fits) == set(calibration.KINDS), key
        for kind, fit in fits.items():
            assert fit["most_likely_class_changed"] == 0 and fit["points"] == record["points"], (key, kind)
            assert fit["nll_fitted"] <= fit["nll_start"] + 1e-9 and fit["parameters"]["kind"] == kind, (key, kind)
        if key in ("spunet", "mean_prob-T1"):                   # at T = 1 the made-up experts are far too sure
            assert fits["global"]["parameters"]["temperature"] > 1.2, key
    learned = json.loads((repo / fit_calibration.stored_path("stacking-seed0")).read_text())["recipe"]
    stored_run = json.loads((repo / runs.report_path("stacking-seed0")).read_text())
    assert learned["run_recipe_sha256"] == stored_run["recipe_sha256"]
    assert learned["model_sha256"] == methods.sha256(repo / "router/runs/stacking-seed0/model.pt")
    fixed = json.loads((repo / fit_calibration.stored_path("mean_prob-T1")).read_text())["recipe"]
    assert fixed["temperatures"] == {"spunet": 1.0, "cenet": 1.0} and fixed["weights_sha256"] is None
    tk = json.loads((repo / fit_calibration.stored_path("class_weights")).read_text())["recipe"]
    assert tk["temperatures"] == fusion_world.T and tk["weights_sha256"] is not None
    assert "most likely class: kept at every point by every calibrator" in out
    assert "7 of 7 methods fitted" in out and "compared before and after calibration on\nfinal_eval only" in out
    row = next(line for line in out.splitlines() if line.startswith("router-lambda1-tau1-seed0 "))
    assert "same" in row

    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", *WANTED) == 0
    out = capsys.readouterr().out
    assert len(uploads) == count + len(WANTED) and out.count("is already in the checkpoint repo") == len(WANTED)

    assert call(monkeypatch, fit_calibration, "fit_calibration.py", "--table") == 0      # all 20: 7 of them stored
    out = capsys.readouterr().out
    assert "7 of 20 methods fitted" in out and "not fitted yet: cenet, mean_prob-Tk" in out
    gate = json.loads((repo / gate2.STORED).read_text())                      # the router is the one of Gate 2
    (repo / gate2.STORED).write_text(json.dumps({"choices": {"router": {"lambda_route": 0.5, "tau": 0.25}}}))
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", "--table") == 0
    out = capsys.readouterr().out
    assert "6 of 20 methods fitted" in out
    assert "router-lambda0.5-tau0.25-seed0, router-lambda0.5-tau0.25-seed1, router-lambda0.5-tau0.25-seed2" in out
    (repo / gate2.STORED).write_text(json.dumps(gate))

    record = json.loads((repo / fit_calibration.stored_path("spunet")).read_text())
    record["recipe_sha256"] = "0" * 64                         # stored with another recipe: refused, then replaced
    (repo / fit_calibration.stored_path("spunet")).write_text(json.dumps(record))
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "spunet") == 1
    assert "with another recipe" in capsys.readouterr().out and len(uploads) == count + len(WANTED)
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "spunet", "--force") == 0
    assert len(uploads) == count + len(WANTED) + 1


def test_a_pass_that_does_not_give_the_stored_scores_is_refused(world, monkeypatch, capsys):
    tmp, repo, uploads, arguments = stored_world(world, monkeypatch, capsys)
    path = repo / runs.fusion_report_path("as-stored")
    report = json.loads(path.read_text())
    report["methods"]["spunet"]["miou"] += 1e-6
    path.write_text(json.dumps(report))
    count = len(uploads)
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "spunet", "cenet") == 1
    out = capsys.readouterr().out
    assert "STOP: spunet: this pass does not reproduce the stored mIoU" in out
    assert len(uploads) == count + 1 and (repo / fit_calibration.stored_path("cenet")).exists()   # cenet still fitted
    assert not (repo / fit_calibration.stored_path("spunet")).exists()


def test_runs_and_files_that_do_not_fit_are_refused(world, monkeypatch, capsys):
    tmp, repo, uploads, arguments = stored_world(world, monkeypatch, capsys)
    count = len(uploads)
    report = json.loads((repo / runs.report_path("stacking-seed0")).read_text())
    model_file, stats = repo / "router/runs/stacking-seed0/model.pt", json.loads(
        arguments[arguments.index("--feature-stats") + 1].read_text())
    method = next(m for m in methods.every_method(1.0, 1.0) if m.key == "stacking-seed0")
    sha = methods.sha256(arguments[arguments.index("--feature-stats") + 1])
    other = {**report, "recipe": {**report["recipe"], "temperatures": {"spunet": 1.0, "cenet": 1.0}}}
    assert "was trained at the temperatures" in methods.learned(method, model_file, other, fusion_world.T, stats, sha,
                                                                fusion_world.SOURCE, "cpu")[1]
    ablation = {**report, "recipe": {**report["recipe"], "without": "geometry"}}
    assert "an ablation of PLAN" in methods.learned(method, model_file, ablation, fusion_world.T, stats, sha,
                                                    fusion_world.SOURCE, "cpu")[1]
    assert "other input statistics" in methods.learned(method, model_file, report, fusion_world.T, stats, "1" * 64,
                                                       fusion_world.SOURCE, "cpu")[1]
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "stacking-seed1") == 1
    assert "STOP: stacking-seed1 is not in the checkpoint repo; train it first" in capsys.readouterr().out
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "nonsense") == 1
    assert "STOP: unknown methods ['nonsense']" in capsys.readouterr().out
    path = repo / runs.fusion_report_path("temperatures")
    stored = path.read_text()
    report = json.loads(stored)
    report["recipe"]["weights_sha256"] = "2" * 64                 # stored with other weights of baselines 4 and 5
    path.write_text(json.dumps(report))
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "class_weights") == 1
    assert "with other weights of baselines 4 and 5" in capsys.readouterr().out
    report["recipe"]["temperatures"] = {"spunet": 1.0, "cenet": 1.0}   # and at other temperatures
    path.write_text(json.dumps(report))
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "mean_prob-Tk") == 1
    assert "was computed at the temperatures" in capsys.readouterr().out
    path.write_text(stored)
    sampled = list(arguments)                                    # a fitted file from a sample, in a real fit
    sampled[sampled.index("--temperatures") + 1] = tmp / "temperatures.json"
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *sampled, "--methods", "spunet") == 1
    assert "was fitted on a sample; a real fit needs the real file" in capsys.readouterr().out
    (tmp / "dumps" / "cenet" / "sequences").rename(tmp / "dumps" / "cenet" / "moved")
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "spunet") == 1
    assert "lack an expert output" in capsys.readouterr().out
    (tmp / "dumps" / "cenet" / "moved").rename(tmp / "dumps" / "cenet" / "sequences")
    (repo / gate2.STORED).unlink()
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--methods", "spunet") == 1
    assert "holds no Gate 2 result" in capsys.readouterr().out and len(uploads) == count


def test_a_sample_is_fitted_but_never_uploaded_nor_checked(world, monkeypatch, capsys):
    tmp, repo, uploads, arguments = stored_world(world, monkeypatch, capsys)
    count = len(uploads)
    assert call(monkeypatch, fit_calibration, "fit_calibration.py", *arguments, "--frames-per-role", 2,
                "--methods", "mean_prob-Tk", "router-lambda1-tau1-seed0") == 0
    out = capsys.readouterr().out
    assert len(uploads) == count and "A SAMPLE" in out and "a sample: not checked against stored scores" in out
    record = json.loads((tmp / "results/router/calibration/mean_prob-Tk_sample.json").read_text())
    assert record["sample_only"] is True and record["frames"] == 2 and record["check"]["stored_miou"] is None
