"""The RQ2 ablation "per-point vs neighbourhood" (docs/PLAN.md §7, §10; scope of 9 Dec, §16): the 76 neighbourhood
inputs (router/features.py `context`), the neighbours of every point (router/neighbours.py), the three models with
those inputs, the points that carry them, their statistics (scripts/fit_neighbourhood_stats.py), the training
scripts with --neighbourhood, and the job (scripts/neighbourhood.py); and its size control, the per-point router with
both hidden layers 92 wide (scripts/train_router.py --hidden 92). Made-up data only."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import fusion_world  # noqa: E402  (tests/fusion_world.py)
from eval import metrics  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from router import data, features, files, methods, models, neighbours, runs, training  # noqa: E402
from scripts import (_common, fit_neighbourhood_stats, gate2, hf_store, neighbourhood, train_amvnet,  # noqa: E402
                     train_router, train_stacking)
from test_amvnet import each_wrong_on_one_class, scan, standardiser  # noqa: E402
from test_router_grid import report as made_up_report  # noqa: E402

C = fusion_world.C
T = [fusion_world.T["spunet"], fusion_world.T["cenet"]]
SCRIPTS = {"router": train_router, "stacking": train_stacking, "amvnet": train_amvnet}


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------- the inputs and the neighbours

def test_the_inputs_are_the_mean_and_the_largest_probability_over_the_15_nearest_other_points():
    frame = scan(n=250, seed=4)
    index = neighbours.every_point(frame.xyz)
    assert index.dtype == np.int32 and index.shape == (250, 15)
    assert not (index == np.arange(250)[:, None]).any()                       # a point is never its own neighbour
    assert np.array_equal(index, neighbours.nearest(frame.xyz, np.arange(250)))
    distance = np.sqrt(((frame.xyz[:, None, :].astype(np.float64) - frame.xyz[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(distance, np.inf)
    for i in (0, 77, 249):                                                    # the 15 smallest distances, by brute force
        assert np.allclose(np.sort(distance[i, index[i]]), np.sort(distance[i])[:15])

    log_q = features.tempered([torch.from_numpy(logp) for logp in frame.logps], T)
    context = features.context(log_q, torch.from_numpy(index))
    assert context.shape == (250, 76) and context.dtype == torch.float32 and len(features.CONTEXT_NAMES) == 76
    assert features.CONTEXT_NAMES[0] == "spunet_neighbours_mean_q00" and features.CONTEXT_NAMES[-1] == "cenet_neighbours_max_q18"
    column = {name: c for c, name in enumerate(features.CONTEXT_NAMES)}
    for k, expert in enumerate(dumps.EXPERTS):
        q = np.exp(log_q[k].numpy().astype(np.float64))
        for i in (3, 140):
            for c in (0, 7, 18):
                around = q[index[i], c]
                assert context[i, column[f"{expert}_neighbours_mean_q{c:02d}"]].item() == pytest.approx(around.mean(), rel=1e-5)
                assert context[i, column[f"{expert}_neighbours_max_q{c:02d}"]].item() == pytest.approx(around.max(), rel=1e-5)
    # the mean over the neighbours of a distribution is a distribution
    for k in range(2):
        assert torch.allclose(context[:, 38 * k: 38 * k + 19].sum(dim=1), torch.ones(250), atol=1e-5)
    with pytest.raises(ValueError, match="outside the scan"):
        features.context(log_q, torch.from_numpy(index) + 1)
    with pytest.raises(ValueError, match="same points"):
        features.context([q[:100] for q in log_q], torch.from_numpy(index))


def test_baseline_7_takes_exactly_its_own_neighbours_from_those_of_every_point():
    for seed in (0, 5):
        frame = scan(n=300, seed=seed)
        for temperatures in ([1.0, 1.0], T):
            own = neighbours.of_frame(frame.xyz, frame.logps, temperatures)
            taken = neighbours.disputed_among(neighbours.every_point(frame.xyz), frame.logps, temperatures)
            assert len(own.rows) > 0 and np.array_equal(own.rows, taken.rows) and np.array_equal(own.index, taken.index)
    with pytest.raises(ValueError, match="describe 299 points"):
        neighbours.disputed_among(neighbours.every_point(frame.xyz)[:299], frame.logps, T)


def context_points(seed: int = 0, with_head: bool = False):
    """A made-up scan as the models read it, with the neighbourhood inputs (made-up statistics)."""
    frame = scan(n=300, seed=seed)
    frame.neighbourhood = neighbours.every_point(frame.xyz)
    if with_head:
        frame.neighbours = neighbours.disputed_among(frame.neighbourhood, frame.logps, T)
    given = standardiser()
    rng = np.random.default_rng(seed)
    given.context_mean = torch.from_numpy(rng.random(76).astype(np.float32) * 0.1)
    given.context_std = torch.from_numpy(rng.random(76).astype(np.float32) * 0.2 + 0.01)
    return frame, given, training.points_of(frame, T, given, "cpu")


def test_the_points_carry_the_standardised_neighbourhood_inputs_only_when_asked_for():
    frame, given, points = context_points()
    log_q = features.tempered([torch.from_numpy(logp) for logp in frame.logps], T)
    raw = features.context(log_q, torch.from_numpy(frame.neighbourhood))
    assert torch.allclose(points.context, (raw - given.context_mean) / given.context_std)
    kept = training.labelled(points)
    keep = torch.from_numpy(frame.target != 255)
    assert torch.equal(kept.context, points.context[keep]) and len(kept.context) == int(keep.sum()) < 300
    frame.neighbourhood = None                                     # a plain scan: nothing changes for the other runs
    plain = training.points_of(frame, T, given, "cpu")
    assert plain.context is None and training.labelled(plain).context is None
    assert torch.equal(plain.x, points.x) and torch.equal(plain.log_q, points.log_q)
    frame.neighbourhood = neighbours.every_point(frame.xyz)
    with pytest.raises(ValueError, match="need their statistics"):
        training.points_of(frame, T, standardiser(), "cpu")
    stats = {"mean": [0.0] * 13, "std": [1.0] * 13, "log_q": {"mean": [0.0] * 38, "std": [1.0] * 38}}
    both = training.Standardiser.from_stats(stats, "cpu", {"mean": [0.5] * 76, "std": [2.0] * 76})
    assert both.context_mean.tolist() == [0.5] * 76 and both.context_std.tolist() == [2.0] * 76
    assert training.Standardiser.from_stats(stats, "cpu").context_mean is None


def test_with_the_neighbourhood_inputs_the_three_models_grow_as_planned_and_read_them():
    assert models.CONTEXT_INPUTS == 76
    expected = {"router": ((13, 5_186), (89, 10_050)), "stacking": ((51, 25_619), (127, 35_347)),
                "stacking_residual": ((51, 25_619), (127, 35_347))}
    for method, ((inputs, count), (inputs_nb, count_nb)) in expected.items():
        plain, wider = models.build(method), models.build(method, context=True)
        assert (plain.net[0].in_features, models.parameter_count(plain)) == (inputs, count)
        assert (wider.net[0].in_features, models.parameter_count(wider)) == (inputs_nb, count_nb)
    assert models.parameter_count(models.build("amvnet")) == 8_881
    assert models.parameter_count(models.build("amvnet", context=True)) == 8_881 + 76 * 19 == 10_325
    assert models.build("amvnet", context=True).fc.in_features == 118 + 64
    with pytest.raises(ValueError, match="not to a part of them"):
        models.build("router", context=True, columns=[0, 1])
    with pytest.raises(ValueError, match="takes no options"):
        models.build("stacking", context=True, columns=[0, 1])

    _, _, points = context_points(seed=1, with_head=True)
    kept = training.labelled(points)
    bare = training.labelled(training.Points(points.x, points.base, points.target, points.log_q, points.range_bin,
                                             points.head, points.head_input, points.neighbour_input))
    torch.manual_seed(0)
    for method in ("router", "stacking", "stacking_residual", "amvnet"):
        plain, wider = models.build(method), models.build(method, context=True)
        for model in (plain, wider):
            last = model.fc if method == "amvnet" else model.net[-1]
            torch.nn.init.normal_(last.weight)                       # so that every input matters
        # a per-point model never reads the neighbourhood inputs, even when the points carry them
        assert torch.equal(plain.log_prob(kept), plain.log_prob(bare))
        # a model with them refuses points without them, and reads them when they are there
        with pytest.raises(ValueError, match="reads the neighbourhood inputs"):
            wider.log_prob(bare)
        changed = training.Points(**{**kept.__dict__, "context": kept.context + 1.0})
        moved = ~torch.isclose(wider.log_prob(kept), wider.log_prob(changed)).all(dim=1)
        if method == "amvnet":   # only the disputed points go to the head
            assert moved.any() and not moved[~kept.head].any() and moved[kept.head].float().mean() > 0.9
        else:                    # (a point may not move where a softmax is saturated or every ReLU is off)
            assert moved.float().mean() > 0.9, method
    # baseline 7's head reads each disputed point's own 76 inputs after its 42
    head = models.build("amvnet", context=True)
    rows = torch.nonzero(kept.head).flatten()
    out = head.log_prob(kept)
    for i in (0, len(rows) // 2, len(rows) - 1):
        point = torch.cat([kept.head_input[i], kept.context[rows[i]]]).unsqueeze(0)
        assert torch.allclose(out[rows[i]], head.head(point, kept.neighbour_input[i:i + 1])[0], atol=1e-6)
    router = models.build("router", context=True)
    assert torch.equal(router.read(kept), torch.cat([kept.inputs, kept.context], dim=1))
    assert torch.equal(models.build("router").read(kept), kept.inputs)
    # before training the router with the neighbourhood inputs is still the mean of probabilities at T_k
    mean = torch.logsumexp(kept.log_q, dim=1) - np.log(2.0)
    assert torch.allclose(router.log_prob(kept), mean, atol=1e-6)
    loss, parts = training.router_objective(torch.ones(C), lambda_route=1.0, tau=1.0, lambda_balance=0.1,
                                            h_floor=0.3466)(router, kept)
    loss.backward()
    assert torch.isfinite(loss) and router.net[-1].weight.grad.abs().sum() > 0 and set(parts) >= {"route", "balance"}


# ---------------------------------------------------------------------------- the run names and the list of runs

def test_the_nine_runs_are_the_three_methods_of_gate_2_with_three_seeds_each():
    plan = runs.neighbourhood_runs(1.0, 1.0, "stacking")
    assert len(plan) == 9 and len({run["name"] for run in plan}) == 9
    assert [run["seed"] for run in plan] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert [run["name"] for run in plan[:3]] == ["router-lambda1-tau1-neighbourhood-seed0", "stacking-neighbourhood-seed0",
                                                 "amvnet-neighbourhood-seed0"]
    assert [run["per_point"] for run in plan[3:6]] == ["router-lambda1-tau1-seed1", "stacking-seed1", "amvnet-seed1"]
    assert [run["arguments"] for run in plan[6:]] == [
        ["--lambda-route", "1", "--tau", "1", "--seed", "2", "--neighbourhood"],
        ["--method", "stacking", "--seed", "2", "--neighbourhood"], ["--seed", "2", "--neighbourhood"]]
    assert [runs.NEIGHBOURHOOD_SCRIPTS[run["script"]] for run in plan[:3]] == ["train_router.py", "train_stacking.py",
                                                                              "train_amvnet.py"]
    # the per-point runs are the stored ones: the grid's router and the learned baselines under their names
    assert plan[0]["per_point"] in {run["name"] for run in runs.grid()}
    assert runs.learned_name("stacking", 1) == "stacking-seed1" and runs.learned_name("amvnet", 0, True) == "amvnet-neighbourhood-seed0"
    assert runs.neighbourhood_runs(0.5, 0.25, "stacking_residual", (0,))[1]["name"] == "stacking_residual-neighbourhood-seed0"
    with pytest.raises(ValueError, match="unknown stacking variant"):
        runs.neighbourhood_runs(1.0, 1.0, "amvnet")


def test_the_size_control_is_the_per_point_router_at_about_the_size_of_the_neighbourhood_router():
    target = models.parameter_count(models.build("router", context=True))
    wide = models.build("router", hidden=runs.SIZE_CONTROL_HIDDEN)
    assert runs.HIDDEN == 64 and runs.SIZE_CONTROL_HIDDEN == 92 and target == 10_050
    assert models.parameter_count(wide) == 10_030 and wide.net[0].in_features == 13
    assert [layer.out_features for layer in wide.net if isinstance(layer, torch.nn.Linear)] == [92, 92, 2]
    # 92 is the width whose count is nearest to the neighbourhood router's
    counts = {h: models.parameter_count(models.build("router", hidden=h)) for h in range(64, 129)}
    assert min(counts, key=lambda h: abs(counts[h] - target)) == 92 and counts[93] == 10_232
    assert models.parameter_count(models.build("router")) == counts[64] == 5_186
    # before training it is still the mean of probabilities at T_k, and it reads only the 13 inputs
    _, _, points = context_points(seed=2)
    kept = training.labelled(points)
    assert torch.equal(wide.read(kept), kept.inputs)
    assert torch.allclose(wide.log_prob(kept), torch.logsumexp(kept.log_q, dim=1) - np.log(2.0), atol=1e-6)
    plan = runs.size_control_runs(1.0, 1.0)
    assert [run["name"] for run in plan] == [f"router-lambda1-tau1-hidden92-seed{seed}" for seed in (0, 1, 2)]
    assert [run["per_point"] for run in plan] == [f"router-lambda1-tau1-seed{seed}" for seed in (0, 1, 2)]
    assert [run["neighbourhood"] for run in plan] == [f"router-lambda1-tau1-neighbourhood-seed{seed}" for seed in (0, 1, 2)]
    assert plan[2]["arguments"] == ["--lambda-route", "1", "--tau", "1", "--seed", "2", "--hidden", "92"]
    assert {run["script"] for run in plan} == {"router"} and plan[0]["per_point"] in {run["name"] for run in runs.grid()}
    assert runs.run_name(1.0, 1.0, 0, hidden=64) == "router-lambda1-tau1-seed0"
    with pytest.raises(ValueError, match="at least 1"):
        runs.run_name(1.0, 1.0, 0, hidden=0)


# ---------------------------------------------------------------------------- the scripts on a made-up world

@pytest.fixture
def world(tmp_path, monkeypatch):
    names, uploads, common = fusion_world.build(tmp_path, monkeypatch, each_wrong_on_one_class)
    return tmp_path, names, uploads, common


def run(monkeypatch, script: str, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [f"{script}.py", *map(str, argv)])
    return _common.run_masked(SCRIPTS[script].main if script in SCRIPTS else fit_neighbourhood_stats.main)


def stats_file(tmp: Path, monkeypatch, capsys, common: tuple) -> Path:
    """The neighbourhood statistics of the world's training scans (a sample run), from scripts/fit_neighbourhood_stats.py."""
    temperatures = common[common.index("--temperatures") + 1]
    assert run(monkeypatch, "fit_neighbourhood_stats", "--dumps", tmp / "dumps", "--data-root", tmp / "data",
               "--temperatures", temperatures, "--workers", 2, "--no-upload", "--frames-per-role", 3) == 0
    capsys.readouterr()
    return tmp / "results" / "router" / "feature_stats_neighbourhood_sample.json"


def test_the_statistics_are_those_of_every_point_of_the_training_scans(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    temperatures = common[common.index("--temperatures") + 1]
    assert run(monkeypatch, "fit_neighbourhood_stats", "--dumps", tmp / "dumps", "--data-root", tmp / "data",
               "--temperatures", temperatures, "--workers", 2, "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    stats = json.loads((tmp / "results" / "router" / "feature_stats_neighbourhood_sample.json").read_text())
    direct, points = features.Statistics(size=76), 0
    for name in names["router_train"]:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        log_q = features.tempered([torch.from_numpy(logp) for logp in frame.logps], T)
        direct.add(features.context(log_q, torch.from_numpy(neighbours.every_point(frame.xyz))))
        points += len(frame.xyz)
    expected = direct.result()
    assert stats["points"] == points == expected["points"] and stats["frames"] == 3 and stats["sample_only"] is True
    assert stats["features"] == list(features.CONTEXT_NAMES) and stats["neighbours"] == 15
    assert stats["temperatures"] == fusion_world.T and stats["sources"] == fusion_world.SOURCE
    for key in ("mean", "std", "min", "max"):   # float32 inputs, computed on the GPU there when there is one
        assert np.allclose(stats[key], expected[key], rtol=1e-6, atol=1e-9), key
    assert stats["reach_in_std"] == fit_neighbourhood_stats.reach_in_std(stats) and len(stats["reach_in_std"]) == 76
    # the reach on known numbers: the farther side counts, above or below the mean; a constant column reaches 0
    known = {"mean": [0.5, 0.5, 0.2], "std": [0.1, 0.1, 0.0], "min": [0.0, 0.45, 0.2], "max": [0.6, 0.9, 0.2]}
    assert fit_neighbourhood_stats.reach_in_std(known) == pytest.approx([5.0, 4.0, 0.0])
    assert uploads == [] and "not uploaded (statistics of a sample are never uploaded)" in out and out.isascii()
    assert files.read_context_stats(tmp / "results" / "router" / "feature_stats_neighbourhood_sample.json",
                                    fusion_world_sources(), fusion_world.T, features.CONTEXT_NAMES, 15)[1] is None


def fusion_world_sources() -> dict:
    return {expert: dict(source) for expert, source in fusion_world.SOURCE.items()}


def test_the_statistics_file_is_refused_for_other_inputs_checkpoints_or_temperatures(tmp_path):
    good = {"features": list(features.CONTEXT_NAMES), "neighbours": 15, "sources": fusion_world.SOURCE,
            "temperatures": fusion_world.T, "mean": [0.0] * 76, "std": [1.0] * 76}
    cases = {"does not describe the 76": {"features": list(features.CONTEXT_NAMES[:75])},
             "over 10 neighbours": {"neighbours": 10},
             "fitted for checkpoint": {"sources": {**fusion_world.SOURCE, "cenet": {"checkpoint_sha256": "ef" * 32}}},
             "the ones in use are": {"temperatures": {"spunet": 1.0, "cenet": 1.0}}}
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(good))
    assert files.read_context_stats(path, fusion_world_sources(), fusion_world.T, features.CONTEXT_NAMES, 15)[1] is None
    for reason, change in cases.items():
        path.write_text(json.dumps({**good, **change}))
        stats, refusal = files.read_context_stats(path, fusion_world_sources(), fusion_world.T, features.CONTEXT_NAMES, 15)
        assert stats is None and reason in refusal, reason


ROUTER = ("--lambda-route", 1, "--tau", 1)
ARGUMENTS = {"router": ROUTER, "stacking": ("--method", "stacking"), "amvnet": ()}
NAMES = {"router": "router-lambda1-tau1", "stacking": "stacking", "amvnet": "amvnet"}
PARAMETERS = {"router": (5_186, 10_050), "stacking": (25_619, 35_347), "amvnet": (8_881, 10_325)}
MODEL_BEFORE = {   # the model of each recipe as stored for the runs of the grid and of the baselines (17 and 18 Nov)
    "router": "MLP 13 -> 64 -> 64 -> 2, ReLU; weights = softmax of its output; last layer starts at zero; "
              "prediction = sum_k w_k softmax(logp_k / T_k)",
    "stacking": "MLP 51 -> 128 -> 128 -> 19, ReLU",
    "amvnet": "agreeing points: softmax(mean_k ln q_k); disputed points (cosine similarity of q_1 and q_2 below 0.85): shared "
              "MLP 41 -> 64 -> 64, ReLU, over the 15 nearest other points of the scan (both q_k, offset in m), max-pool, "
              "then one linear layer from the point's 42 inputs (both q_k, xyz / 10 m, intensity) and the pooled 64 to 19"}


@pytest.mark.parametrize("method", ["router", "stacking", "amvnet"])
def test_a_run_with_the_neighbourhood_inputs_is_named_and_recorded_apart_and_a_plain_run_is_unchanged(
        world, monkeypatch, capsys, method):
    tmp, names, uploads, common = world
    stats = stats_file(tmp, monkeypatch, capsys, common)
    assert run(monkeypatch, method, *ARGUMENTS[method], *common, "--frames-per-role", 3, "--epochs", 2) == 0
    plain_out = capsys.readouterr().out
    assert run(monkeypatch, method, *ARGUMENTS[method], *common, "--frames-per-role", 3, "--epochs", 2, "--neighbourhood",
               "--neighbourhood-stats", stats) == 0
    out = capsys.readouterr().out
    folder = tmp / "results" / "router" / "runs"
    plain = json.loads((folder / f"{NAMES[method]}-seed0" / "report.json").read_text())
    wider = json.loads((folder / f"{NAMES[method]}-neighbourhood-seed0" / "report.json").read_text())
    # the plain run: its recipe is what the stored runs have, with nothing of the ablation in it
    assert "neighbourhood" not in plain["recipe"] and plain["recipe"]["model"] == MODEL_BEFORE[method]
    assert plain["parameters"] == PARAMETERS[method][0] and "neighbourhood" not in plain_out
    # the run with the neighbourhood inputs: its own name, its inputs and their statistics in its recipe
    recipe = wider["recipe"]
    assert wider["parameters"] == PARAMETERS[method][1]
    assert recipe["neighbourhood"]["inputs"] == list(features.CONTEXT_NAMES) and recipe["neighbourhood"]["neighbours"] == 15
    assert recipe["neighbourhood"]["stats_sha256"] == sha256(stats)
    assert {key: value for key, value in recipe.items() if key not in ("neighbourhood", "model")} == \
        {key: value for key, value in plain["recipe"].items() if key != "model"}
    assert {"router": "MLP 89 -> 64", "stacking": "MLP 127 -> 128", "amvnet": "the point's 118 inputs"}[method] in recipe["model"]
    assert "the 76 neighbourhood inputs" in out and out.isascii()
    assert "the 15 nearest neighbours of every point of the 3 training scans found in" in out
    saved = torch.load(folder / f"{NAMES[method]}-neighbourhood-seed0" / "model.pt", weights_only=False)
    model = models.build(method, context=True)
    model.load_state_dict(saved["state_dict"])
    assert wider["dev"]["points"] == plain["dev"]["points"]
    # its dev score is that of the stored model on points built here, each with the neighbours of every point
    given = training.Standardiser.from_stats(json.loads(Path(common[common.index("--feature-stats") + 1]).read_text()),
                                             "cpu", json.loads(stats.read_text()))
    evaluator = metrics.Evaluator()
    for name in names["router_dev"]:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        frame.neighbourhood = neighbours.every_point(frame.xyz)
        if method == "amvnet":
            frame.neighbours = neighbours.of_frame(frame.xyz, frame.logps, T)
        keep = frame.target != metrics.IGNORE
        prob = training.predict(model, training.labelled(training.points_of(frame, T, given, "cpu")))
        evaluator.add(frame.target[keep], frame.xyz[keep], prob=prob.numpy())
    assert evaluator.summary()["miou"] == pytest.approx(wider["dev"]["miou"], abs=1e-6)
    if method == "amvnet":   # the same disputed points as without the ablation
        assert wider["disputed"]["points"] == plain["disputed"]["points"] > 0
    if method == "router":
        assert wider["routing"]["points"] == wider["dev"]["points"]
    assert uploads == []


def test_a_run_of_the_size_control_is_the_per_point_router_widened_and_nothing_else(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    assert run(monkeypatch, "router", *ROUTER, *common, "--frames-per-role", 3, "--epochs", 2) == 0
    capsys.readouterr()
    assert run(monkeypatch, "router", *ROUTER, *common, "--frames-per-role", 3, "--epochs", 2, "--hidden", 92) == 0
    out = capsys.readouterr().out
    folder = tmp / "results" / "router" / "runs"
    plain = json.loads((folder / "router-lambda1-tau1-seed0" / "report.json").read_text())
    wide = json.loads((folder / "router-lambda1-tau1-hidden92-seed0" / "report.json").read_text())
    assert "hidden" not in plain["recipe"] and plain["recipe"]["model"] == MODEL_BEFORE["router"]
    assert wide["parameters"] == 10_030 and wide["recipe"]["hidden"] == 92
    assert wide["recipe"]["model"] == MODEL_BEFORE["router"].replace("64 -> 64", "92 -> 92")
    assert {key: value for key, value in wide["recipe"].items() if key not in ("hidden", "model")} == \
        {key: value for key, value in plain["recipe"].items() if key != "model"}
    assert "width 92 in both hidden layers" in out and "neighbours" not in out and out.isascii()
    # its dev score is that of the stored model, rebuilt at width 92
    saved = torch.load(folder / "router-lambda1-tau1-hidden92-seed0" / "model.pt", weights_only=False)
    model = models.build("router", hidden=92)
    model.load_state_dict(saved["state_dict"])
    given = training.Standardiser.from_stats(json.loads(Path(common[common.index("--feature-stats") + 1]).read_text()),
                                             "cpu")
    evaluator = metrics.Evaluator()
    for name in names["router_dev"]:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        keep = frame.target != metrics.IGNORE
        prob = training.predict(model, training.labelled(training.points_of(frame, T, given, "cpu")))
        evaluator.add(frame.target[keep], frame.xyz[keep], prob=prob.numpy())
    assert evaluator.summary()["miou"] == pytest.approx(wide["dev"]["miou"], abs=1e-6)
    assert wide["routing"]["points"] == wide["dev"]["points"] == plain["dev"]["points"]
    # it changes the size only: not with another ablation, and never below 1
    for extra in (("--neighbourhood",), ("--without", "geometry"), ("--unit-temperatures",)):
        assert run(monkeypatch, "router", *ROUTER, *common, "--frames-per-role", 3, "--hidden", 92, *extra) == 1
        assert "not to be combined with --neighbourhood, --without or --unit-temperatures" in capsys.readouterr().out
    assert run(monkeypatch, "router", *ROUTER, *common, "--frames-per-role", 3, "--hidden", 0) == 1
    assert "STOP: --hidden must be at least 1" in capsys.readouterr().out
    assert uploads == []


def test_runs_with_the_neighbourhood_inputs_refuse_what_does_not_fit(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    stats = stats_file(tmp, monkeypatch, capsys, common)
    other = tmp / "other_stats.json"
    other.write_text(json.dumps({**json.loads(stats.read_text()), "temperatures": {"spunet": 1.0, "cenet": 1.0}}))
    assert run(monkeypatch, "stacking", "--method", "stacking", *common, "--frames-per-role", 3, "--neighbourhood",
               "--neighbourhood-stats", other) == 1
    assert "STOP: " in capsys.readouterr().out
    for extra in (("--without", "geometry"), ("--unit-temperatures",)):
        assert run(monkeypatch, "router", *ROUTER, *extra, *common, "--frames-per-role", 3, "--neighbourhood",
                   "--neighbourhood-stats", stats) == 1
        assert "not to be combined with --without or --unit-temperatures" in capsys.readouterr().out
    # a real run refuses statistics of a sample
    real = fusion_world.make_real(tmp, monkeypatch, names, common)
    assert run(monkeypatch, "amvnet", *real, "--neighbourhood", "--neighbourhood-stats", stats, "--no-upload") == 1
    assert "was fitted on a sample of router_train" in capsys.readouterr().out
    assert uploads == []


def test_final_eval_never_takes_a_run_with_the_neighbourhood_inputs(tmp_path):
    model = models.build("router", context=True)
    torch.save({"state_dict": model.state_dict(), "method": "router", "recipe_sha256": "x"}, tmp_path / "model.pt")
    report = {"recipe_sha256": "x", "recipe": {"method": "router", "neighbourhood": {"neighbours": 15}}}
    method = methods.Method("router-lambda1-tau1-seed0", "router", "router", "router-lambda1-tau1-seed0", None, 0)
    predictor, refusal = methods.learned(method, tmp_path / "model.pt", report, fusion_world.T, {}, "y",
                                         fusion_world.SOURCE, "cpu")
    assert predictor is None and "an ablation of PLAN" in refusal
    # nor one of its size control
    torch.save({"state_dict": models.build("router", hidden=92).state_dict(), "method": "router", "recipe_sha256": "x"},
               tmp_path / "model.pt")
    report = {"recipe_sha256": "x", "recipe": {"method": "router", "hidden": 92}}
    predictor, refusal = methods.learned(method, tmp_path / "model.pt", report, fusion_world.T, {}, "y",
                                         fusion_world.SOURCE, "cpu")
    assert predictor is None and "an ablation of PLAN" in refusal


# ---------------------------------------------------------------------------- scripts/neighbourhood.py

def test_the_job_computes_the_statistics_once_trains_the_runs_and_shows_them_beside_the_per_point_runs(
        world, monkeypatch, capsys):
    """scripts/neighbourhood.py with the real scripts behind it, seed 0 only: the command lines it issues are accepted,
    the statistics are computed, stored and used, the runs get the names it looks for, and its table reads them."""
    tmp, names, uploads, common = world
    common = fusion_world.make_real(tmp, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp, monkeypatch, uploads)
    (repo / "router").mkdir(parents=True)
    (repo / gate2.STORED).write_text(json.dumps({"choices": {"router": {"lambda_route": 1.0, "tau": 1.0},
                                                             "stacking": {"method": "stacking"}}}))
    for method in ("router", "stacking", "amvnet"):                        # the stored per-point runs, seed 0
        assert run(monkeypatch, method, *ARGUMENTS[method], *common, "--epochs", 1) == 0
    capsys.readouterr()
    launched = []

    def launch(command):   # the job starts one process per script; here the same command line runs in this process
        launched.append(command)
        script = Path(command[1]).stem
        if script == "fit_neighbourhood_stats":
            temperatures = common[common.index("--temperatures") + 1]
            return run(monkeypatch, script, *command[2:], "--dumps", tmp / "dumps", "--data-root", tmp / "data",
                       "--temperatures", temperatures, "--workers", 2)
        method = {"train_router": "router", "train_stacking": "stacking", "train_amvnet": "amvnet"}[script]
        return run(monkeypatch, method, *command[2:], *common, "--epochs", 1)

    monkeypatch.setattr(neighbourhood, "launch", launch)
    monkeypatch.setattr(sys, "argv", ["neighbourhood.py", "--seeds", "0"])
    assert _common.run_masked(neighbourhood.main) == 0
    out = capsys.readouterr().out
    assert [Path(command[1]).name for command in launched] == ["fit_neighbourhood_stats.py", "train_router.py",
                                                                "train_stacking.py", "train_amvnet.py", "train_router.py"]
    assert launched[0][2:] == [] and launched[4][2:] == runs.size_control_runs(1.0, 1.0, (0,))[0]["arguments"] + [
        "--max-minutes", "60"]
    stored_stats = repo / files.FEATURE_STATS_CONTEXT
    assert json.loads(stored_stats.read_text())["sample_only"] is False
    plan = runs.neighbourhood_runs(1.0, 1.0, "stacking", (0,))
    lines = out[out.index("=== RQ2, per-point vs neighbourhood, on router_dev"):].splitlines()
    for item in plan:
        stored = json.loads((repo / runs.report_path(item["name"])).read_text())
        base = json.loads((repo / runs.report_path(item["per_point"])).read_text())
        assert stored["sample_only"] is False and stored["recipe"]["neighbourhood"]["stats_sha256"] == sha256(stored_stats)
        assert f"=== neighbourhood: {item['name']} stored after " in out
        row = next(line for line in lines if line.startswith(f"  {item['label']}, neighbourhood "))
        cells = row.split("|")
        assert cells[1] == f"{100 * stored['dev']['miou']:8.2f} "
        assert cells[3].split()[0] == f"{100 * (stored['dev']['miou'] - base['dev']['miou']):+.2f}"
        base_row = next(line for line in lines if line.startswith(f"  {item['label']}, per-point "))
        assert base_row.split("|")[1] == f"{100 * base['dev']['miou']:8.2f} "
        params = next(line for line in lines if line.startswith(f"  {item['label']}, neighbourhood ") and "|" in line
                      and line.split("|")[1].split()[0].replace(",", "").isdigit())
        assert params.split("|")[1].split()[0] == f"{stored['parameters']:,}"
    assert "3 runs, 0 in the checkpoint repo, 3 not yet" in out and "3 of 3 runs are in the checkpoint repo" in out
    assert "=== neighbourhood: the statistics are stored as router/feature_stats_neighbourhood.json ===" in out
    # the size control: stored under its name, and its table compares it with both routers of the same seed
    assert "its size control (the per-point router, width 92): 1 runs, 0 in the checkpoint repo, 1 not yet" in out
    wide = json.loads((repo / runs.report_path("router-lambda1-tau1-hidden92-seed0")).read_text())
    plain = json.loads((repo / runs.report_path("router-lambda1-tau1-seed0")).read_text())
    nb = json.loads((repo / runs.report_path("router-lambda1-tau1-neighbourhood-seed0")).read_text())
    assert wide["parameters"] == 10_030 and wide["recipe"]["hidden"] == 92 and wide["sample_only"] is False
    control = out[out.index("=== RQ2, size control, on router_dev: 1 of 1 runs"):].splitlines()
    for label, stored in (("per-point, width 64 (Gate 2)", plain), ("per-point, width 92", wide),
                          ("neighbourhood, width 64", nb)):
        assert next(line for line in control if line.startswith(f"  {label} ")).split("|")[1] == \
            f"{100 * stored['dev']['miou']:8.2f} "
    for label, a, b in (("width 92 minus width 64 (size alone)", wide, plain),
                        ("neighbourhood minus width 92 (same size)", nb, wide)):
        row = next(line for line in control if line.startswith(f"  {label} "))
        assert row.split("|")[1].split()[0] == f"{100 * (a['dev']['miou'] - b['dev']['miou']):+.2f}"
    assert any(line.startswith("  per-point, width 92 ") and "10,030" in line for line in control)

    count = len(uploads)
    monkeypatch.setattr(sys, "argv", ["neighbourhood.py", "--seeds", "0"])
    assert _common.run_masked(neighbourhood.main) == 0 and len(uploads) == count     # started again: nothing is trained


@pytest.fixture
def made_up(tmp_path, monkeypatch):
    """A stand-in for the checkpoint repo with made-up reports; returns put(name, miou, seed, method)."""
    repo = tmp_path / "repo"

    def put(name: str, miou: float, seed: int, method: str, parameters: int = 100) -> None:
        path = repo / runs.report_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**made_up_report(miou, seed=seed, method=method), "parameters": parameters}))

    (repo / "router").mkdir(parents=True)
    (repo / gate2.STORED).write_text(json.dumps({"choices": {"router": {"lambda_route": 1.0, "tau": 1.0},
                                                             "stacking": {"method": "stacking"}}}))

    def download(kind, name, local_dir):
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / name).read_bytes())
        return target

    monkeypatch.setattr(hf_store, "check", lambda kind, write=True: {"repo": "someone/fake", "private": True})
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*")
                                                                 if p.is_file()))
    monkeypatch.setattr(neighbourhood, "launch", lambda command: pytest.fail(f"--table started {command}"))
    put.repo = repo
    return put


def table(monkeypatch, capsys) -> list[str]:
    monkeypatch.setattr(sys, "argv", ["neighbourhood.py", "--table"])
    assert _common.run_masked(neighbourhood.main) == 0
    out = capsys.readouterr().out
    return out[out.index("=== RQ2, per-point vs neighbourhood"):].splitlines()


def test_the_table_compares_each_method_with_its_own_per_point_runs_by_the_rule(made_up, monkeypatch, capsys):
    values = {   # (per-point, neighbourhood) mIoU of seeds 0, 1, 2
        "router": ((0.6382, 0.6386, 0.6389), (0.6400, 0.6402, 0.6401)),      # +0.15 against a range of 0.07: higher
        "stacking": ((0.5488, 0.5524, 0.5506), (0.5400, 0.5410, 0.5420)),    # -0.96 against 0.36: lower
        "amvnet": ((0.6218, 0.6247, 0.6177), (0.6220, 0.6250, 0.6200))}      # +0.09 against 0.71: within the ranges
    for item in runs.neighbourhood_runs(1.0, 1.0, "stacking"):
        per_point, with_context = values[item["script"]]
        made_up(item["per_point"], per_point[item["seed"]], item["seed"], item["method"], 5_186)
        made_up(item["name"], with_context[item["seed"]], item["seed"], item["method"], 10_050)
    lines = table(monkeypatch, capsys)
    assert lines[0].startswith("=== RQ2, per-point vs neighbourhood, on router_dev (PLAN sections 7, 10): 9 of 9 runs")
    expected = {"router (lambda_route 1, tau 1)": ("+0.15", "0.07", "higher"), "stacking (baseline 6)": ("-0.96", "0.36", "lower"),
                "amvnet (baseline 7)": ("+0.09", "0.70", "within the ranges")}
    for label, (difference, largest, text) in expected.items():
        row = next(line for line in lines if line.startswith(f"  {label}, neighbourhood "))
        cells = row.split("|")
        assert cells[3].split() == [difference, largest] and cells[4].strip() == text, row
        assert next(line for line in lines if line.startswith(f"  {label}, per-point ")).split("|")[3].strip() == ""
    router_row = next(line for line in lines if line.startswith("  router (lambda_route 1, tau 1), neighbourhood "))
    assert router_row.split("|")[1].split() == ["64.00", "64.02", "64.01"] and router_row.split("|")[2].split() == ["64.01", "0.02"]
    means = next(line for line in lines if line.startswith("  router (lambda_route 1, tau 1), neighbourhood ")
                 and "10,050" in line)
    assert means.split("|")[1].split()[0] == "10,050"
    assert any(line.startswith("  car ") for line in lines) and any(line.startswith("  0-10 m ") for line in lines)
    # the size control is still missing: its table says so, and the neighbourhood router still shows
    control = lines[lines.index(next(line for line in lines if line.startswith("=== RQ2, size control"))):]
    assert control[0].startswith("=== RQ2, size control, on router_dev: 0 of 3 runs")
    assert next(line for line in control if line.startswith("  per-point, width 92 ")).endswith("not in the checkpoint repo yet")
    assert next(line for line in control if line.startswith("  width 92 minus width 64")).endswith(
        "not both in the checkpoint repo yet")
    for item, value in zip(runs.size_control_runs(1.0, 1.0), (0.6390, 0.6385, 0.6392)):   # +0.03 against 0.07: within
        made_up(item["name"], value, item["seed"], "router", 10_030)
    lines = table(monkeypatch, capsys)
    control = lines[lines.index(next(line for line in lines if line.startswith("=== RQ2, size control"))):]
    assert control[0].startswith("=== RQ2, size control, on router_dev: 3 of 3 runs")
    row = next(line for line in control if line.startswith("  per-point, width 92 "))
    assert row.split("|")[1].split() == ["63.90", "63.85", "63.92"] and row.split("|")[2].split() == ["63.89", "0.07"]
    for label, (difference, largest, text) in {
            "width 92 minus width 64 (size alone)": ("+0.03", "0.07", "within the ranges"),
            "neighbourhood minus width 92 (same size)": ("+0.12", "0.07", "higher")}.items():
        cells = next(line for line in control if line.startswith(f"  {label} ")).split("|")
        assert cells[1].split() == [difference, largest] and cells[2].strip() == text, label
    assert any(line.startswith("  per-point, width 92 ") and "10,030" in line for line in control)
    assert any(line.startswith("  car ") for line in control)


def test_without_the_statistics_no_run_is_started_and_two_failed_runs_in_a_row_stop_the_job(made_up, monkeypatch, capsys):
    plan = runs.neighbourhood_runs(1.0, 1.0, "stacking")
    for item in plan:
        made_up(item["per_point"], 0.60, item["seed"], item["method"])
    launched = []
    monkeypatch.setattr(neighbourhood, "launch", lambda command: launched.append(command) or 1)
    monkeypatch.setattr(sys, "argv", ["neighbourhood.py"])
    assert _common.run_masked(neighbourhood.main) == 1
    out = capsys.readouterr().out
    assert [Path(command[1]).name for command in launched] == ["fit_neighbourhood_stats.py"]
    assert "the statistics FAILED (exit code 1); the runs with the neighbourhood inputs need them, so nothing is trained" in out
    assert "STOP: 12 runs are still missing" in out
    # with the statistics stored, the runs start in order with the job's time limit; two failures in a row stop the job
    (made_up.repo / files.FEATURE_STATS_CONTEXT).write_text("{}")
    launched.clear()
    assert _common.run_masked(neighbourhood.main) == 1
    out = capsys.readouterr().out
    assert [command[2:] for command in launched] == [plan[0]["arguments"] + ["--max-minutes", "60"],
                                                     plan[1]["arguments"] + ["--max-minutes", "60"]]
    assert "2 runs in a row failed, so the job stops here" in out
    # with only the size control missing, no statistics are computed (it does not use them): its runs start at once
    (made_up.repo / files.FEATURE_STATS_CONTEXT).unlink()
    for item in plan:
        made_up(item["name"], 0.61, item["seed"], item["method"])
    launched.clear()
    assert _common.run_masked(neighbourhood.main) == 1
    out = capsys.readouterr().out
    control = runs.size_control_runs(1.0, 1.0)
    assert [command[2:] for command in launched] == [control[0]["arguments"] + ["--max-minutes", "60"],
                                                     control[1]["arguments"] + ["--max-minutes", "60"]]
    assert [Path(command[1]).name for command in launched] == ["train_router.py"] * 2
    assert "statistics" not in out and "STOP: 3 runs are still missing" in out
    # one run of the size control stored: the job trains the other two and is not done while they fail
    made_up(control[0]["name"], 0.62, 0, "router", 10_030)
    launched.clear()
    assert _common.run_masked(neighbourhood.main) == 1
    out = capsys.readouterr().out
    assert [command[2:] for command in launched] == [control[1]["arguments"] + ["--max-minutes", "60"],
                                                     control[2]["arguments"] + ["--max-minutes", "60"]]
    assert "STOP: 2 runs are still missing" in out and "size control, on router_dev: 1 of 3 runs" in out


def test_the_table_says_what_is_missing_and_the_job_trains_nothing_with_it(made_up, monkeypatch, capsys):
    plan = runs.neighbourhood_runs(1.0, 1.0, "stacking")
    for item in plan:
        made_up(item["per_point"], 0.60, item["seed"], item["method"])
    made_up(plan[0]["name"], 0.61, 0, "router")                    # the router with the neighbourhood inputs, seed 0 only
    lines = table(monkeypatch, capsys)
    assert lines[0].split(": ")[1].startswith("1 of 9 runs")
    row = next(line for line in lines if line.startswith("  router (lambda_route 1, tau 1), neighbourhood "))
    assert "not every seed yet" in row and row.endswith("(1 of 3 seeds)")
    assert next(line for line in lines if line.startswith("  stacking (baseline 6), neighbourhood")).endswith(
        "not in the checkpoint repo yet")
    control = lines[lines.index(next(line for line in lines if line.startswith("=== RQ2, size control"))):]
    assert control[0].startswith("=== RQ2, size control, on router_dev: 0 of 3 runs")
    assert next(line for line in control if line.startswith("  neighbourhood, width 64 ")).endswith("(1 of 3 seeds)")
