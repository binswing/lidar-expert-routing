"""The router: its two extra losses, the model, the objective, the summary of its weights, scripts/train_router.py (PLAN §7)."""
from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import fusion_world  # noqa: E402  (tests/fusion_world.py)
from eval import metrics  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from router import data, diagnostics, features, fusion, losses, models, runs, training  # noqa: E402
from scripts import _common, router_grid, train_router  # noqa: E402

C = 19
LN2 = math.log(2.0)


def binary_entropy(p: float) -> float:
    return -sum(x * math.log(x) for x in (p, 1 - p) if x > 0)


def log_q_with(true_class_probability: list[list[float]], target: list[int], classes: int = 3) -> torch.Tensor:
    """(N, K, classes) log-probabilities in which expert k gives the true class of point i the stated probability
    and spreads the rest evenly over the other classes."""
    n, experts = len(target), len(true_class_probability[0])
    q = torch.empty(n, experts, classes, dtype=torch.float64)
    for i in range(n):
        for k in range(experts):
            p = true_class_probability[i][k]
            q[i, k] = (1 - p) / (classes - 1)
            q[i, k, target[i]] = p
    return torch.log(q)


# ---------------------------------------------------------------------------- the routing loss

def test_the_routing_targets_follow_the_expert_that_gave_the_true_class_more_probability():
    target = torch.tensor([0, 2, 1])
    log_q = log_q_with([[0.8, 0.2], [0.3, 0.3], [0.05, 0.9]], [0, 2, 1]).requires_grad_()
    plain = torch.exp(losses.routing_targets(log_q, target, tau=1.0))
    assert torch.allclose(plain, torch.tensor([[0.8, 0.2], [0.5, 0.5], [0.05 / 0.95, 0.9 / 0.95]], dtype=torch.float64))
    sharp = torch.exp(losses.routing_targets(log_q, target, tau=0.5))            # the probabilities squared
    assert torch.allclose(sharp, torch.tensor([[0.64 / 0.68, 0.04 / 0.68], [0.5, 0.5],
                                               [0.0025 / 0.8125, 0.81 / 0.8125]], dtype=torch.float64))
    assert torch.allclose(plain.sum(dim=1), torch.ones(3, dtype=torch.float64))
    assert not plain.requires_grad                                               # targets: nothing is learned through them
    with pytest.raises(ValueError, match="tau"):
        losses.routing_targets(log_q, target, tau=0.0)
    with pytest.raises(ValueError, match="expected log_q"):
        losses.routing_targets(log_q[:, 0], target, tau=1.0)


def test_the_routing_loss_is_the_mean_kl_divergence_and_is_zero_at_the_targets():
    generator = torch.Generator().manual_seed(0)
    log_q = torch.log_softmax(torch.randn(50, 2, C, generator=generator, dtype=torch.float64), dim=2)
    target = torch.randint(0, C, (50,), generator=generator)
    logits = torch.randn(50, 2, generator=generator, dtype=torch.float64, requires_grad=True)
    log_w = torch.log_softmax(logits, dim=1)
    for tau in (1.0, 0.25):
        ours = losses.routing_loss(log_w, log_q, target, tau)
        manual = 0.0
        for i in range(50):
            raw = [math.exp(float(log_q[i, k, target[i]]) / tau) for k in range(2)]
            r = [value / sum(raw) for value in raw]
            manual += sum(r[k] * (math.log(r[k]) - float(log_w.detach()[i, k])) for k in range(2))
        assert float(ours.detach()) == pytest.approx(manual / 50, rel=1e-9)
        at_targets = losses.routing_loss(losses.routing_targets(log_q, target, tau), log_q, target, tau)
        assert float(at_targets) == pytest.approx(0.0, abs=1e-12)
    loss = losses.routing_loss(log_w, log_q, target, 1.0)
    loss.backward()
    stepped = torch.log_softmax(logits.detach() - 0.5 * logits.grad, dim=1)       # a step against the gradient
    assert float(losses.routing_loss(stepped, log_q, target, 1.0)) < float(loss.detach())
    empty = losses.routing_loss(log_w.detach()[:0], log_q[:0], target[:0], 1.0)
    assert float(empty) == 0.0
    with pytest.raises(ValueError, match="expected log_w"):
        losses.routing_loss(log_w[:, :1], log_q, target, 1.0)


def test_the_routing_loss_moves_weight_to_the_better_expert():
    log_q = log_q_with([[0.9, 0.1]] * 20 + [[0.1, 0.9]] * 20, [0] * 40)
    target = torch.zeros(40, dtype=torch.int64)
    logits = torch.zeros(40, 2, dtype=torch.float64, requires_grad=True)          # equal weights to begin with
    losses.routing_loss(torch.log_softmax(logits, dim=1), log_q, target, 1.0).backward()
    moved = torch.softmax(logits.detach() - 10.0 * logits.grad, dim=1)
    assert (moved[:20, 0] > 0.5).all() and (moved[20:, 1] > 0.5).all()


# ---------------------------------------------------------------------------- the balance loss

def test_the_balance_loss_counts_only_bins_that_dropped_an_expert():
    h_floor = 0.5 * LN2
    weights = torch.tensor(
        [[0.5, 0.5]] * 4                      # bin 0: balanced point by point
        + [[0.99, 0.01]] * 4                  # bin 1: one expert dropped
        + [[1.0, 0.0], [0.0, 1.0]] * 2        # bin 2: every point decided, but half each way: balanced on average
        + [[0.2, 0.8]] * 4,                   # bin 4: uneven, but above the floor; bin 3 has no point
        dtype=torch.float64)
    bins = torch.tensor([0] * 4 + [1] * 4 + [2] * 4 + [4] * 4)
    loss = losses.balance_loss(torch.log(weights.clamp_min(1e-300)), bins, 5, h_floor)
    assert binary_entropy(0.2) > h_floor > binary_entropy(0.01)
    assert float(loss) == pytest.approx(h_floor - binary_entropy(0.01), rel=1e-9)
    # two dropped bins add up; a floor of 0 switches the term off
    both = torch.cat([weights[4:8], weights[4:8]])
    twice = losses.balance_loss(torch.log(both), torch.tensor([0] * 4 + [3] * 4), 5, h_floor)
    assert float(twice) == pytest.approx(2 * (h_floor - binary_entropy(0.01)), rel=1e-9)
    assert float(losses.balance_loss(torch.log(both), torch.tensor([0] * 4 + [3] * 4), 5, 0.0)) == 0.0
    with pytest.raises(ValueError, match="expected log_w"):
        losses.balance_loss(torch.log(both), torch.tensor([0, 1]), 5, h_floor)


def test_the_balance_loss_pulls_a_dropped_expert_back():
    logits = torch.tensor([[4.0, -4.0]] * 10, dtype=torch.float64, requires_grad=True)
    bins = torch.zeros(10, dtype=torch.int64)
    loss = losses.balance_loss(torch.log_softmax(logits, dim=1), bins, 5, 0.5 * LN2)
    assert float(loss.detach()) > 0
    loss.backward()
    stepped = logits.detach() - 100.0 * logits.grad
    assert float(torch.softmax(stepped, dim=1)[:, 1].mean()) > float(torch.softmax(logits.detach(), dim=1)[:, 1].mean())
    assert float(losses.balance_loss(torch.log_softmax(stepped, dim=1), bins, 5, 0.5 * LN2)) < float(loss.detach())


# ---------------------------------------------------------------------------- the model

def test_the_router_has_the_planned_shape_and_starts_as_the_mean_of_probabilities():
    assert models.METHODS == ("stacking", "stacking_residual", "router", "amvnet")
    torch.manual_seed(0)
    router = models.build("router")
    assert models.parameter_count(router) == (13 * 64 + 64) + (64 * 64 + 64) + (64 * 2 + 2) == 5_186
    rng = np.random.default_rng(0)
    logps = [np.log(rng.dirichlet(np.ones(C) * 0.3, 200)).astype(np.float16) for _ in range(2)]   # as stored
    temperatures = [2.2, 1.9]
    log_q = torch.stack(features.tempered([torch.from_numpy(x) for x in logps], temperatures), dim=1)
    s = torch.randn(200, 13)
    assert torch.equal(torch.exp(router.log_weights(s)).detach(), torch.full((200, 2), 0.5))
    fused = torch.exp(router(s, log_q)).detach()
    assert np.allclose(fused.numpy(), fusion.mean_of_probabilities(logps, temperatures), atol=1e-6)
    # with any weights: they sum to 1, and so does the prediction
    torch.nn.init.normal_(router.net[-1].weight, std=1.0)
    weights = torch.exp(router.log_weights(s)).detach()
    assert not torch.allclose(weights, torch.full((200, 2), 0.5), atol=1e-2)
    assert torch.allclose(weights.sum(dim=1), torch.ones(200), atol=1e-6)
    fused = torch.exp(router(s, log_q)).detach()
    assert torch.allclose(fused.sum(dim=1), torch.ones(200), atol=1e-5)
    by_hand = weights[:, :1] * torch.exp(log_q[:, 0]) + weights[:, 1:] * torch.exp(log_q[:, 1])
    assert torch.allclose(fused, by_hand, atol=1e-6)
    # all weight on one expert gives that expert's distribution
    only_first = models.Router.mix(torch.log(torch.tensor([[1.0, 0.0]])).expand(200, 2), log_q)
    assert torch.allclose(only_first, log_q[:, 0], atol=1e-6)


def test_range_bins_on_the_device_are_those_of_the_metrics():
    edges = list(training.range_edges())
    assert edges[:-1] == [0, 10, 20, 30, 40] and math.isinf(edges[-1])
    rng = np.random.default_rng(1)
    xyz = (rng.normal(0, 18, (5000, 3)) * [1, 1, 0.1]).astype(np.float32)
    xyz[:4] = [[10, 0, 0], [0, 40, 0], [0, 9.999, 0], [0, 0, 0]]                # on an edge: the upper bin
    ours = features.range_bin(torch.from_numpy(xyz), edges)
    assert ours.dtype == torch.int64 and ours[:4].tolist() == [1, 4, 0, 0]
    assert np.array_equal(ours.numpy(), metrics.range_bin(xyz, edges)) and set(ours.tolist()) == {0, 1, 2, 3, 4}


# ---------------------------------------------------------------------------- the objective and the training loop

def toy_points(name: str) -> training.Points:
    """A scan in which the first expert is right where the first router input is positive and the second
    expert elsewhere; the expert that is wrong is as sure of itself as the one that is right."""
    generator = torch.Generator().manual_seed(int(name))
    n = 400
    x = torch.randn(n, 51, generator=generator)
    target = torch.randint(0, C, (n,), generator=generator)
    first_right = x[:, 38] > 0
    logits = torch.randn(n, 2, C, generator=generator)
    says = torch.stack([torch.where(first_right, target, (target + 1) % C),
                        torch.where(first_right, (target + 1) % C, target)], dim=1)
    logits.scatter_add_(2, says.unsqueeze(2), torch.full((n, 2, 1), 5.0))
    log_q = torch.log_softmax(logits, dim=2)
    target = target.clone()
    target[torch.rand(n, generator=generator) < 0.1] = 255
    return training.Points(x, log_q.mean(dim=1), target, log_q, torch.randint(0, 5, (n,), generator=generator))


def test_the_router_objective_adds_the_three_terms():
    torch.manual_seed(0)
    router = models.build("router")
    torch.nn.init.normal_(router.net[-1].weight, std=0.5)
    with torch.no_grad():
        router.net[-1].bias.copy_(torch.tensor([1.5, -1.5]))                      # most weight on the first expert
    points = training.labelled(toy_points("1"))
    assert points.log_q.shape == (len(points.target), 2, C) and points.range_bin.shape == points.target.shape
    assert points.inputs.shape == (len(points.target), 13) and torch.equal(points.inputs, points.x[:, 38:])
    class_weights = torch.rand(C) + 0.1
    segmentation = float(training.segmentation_objective(class_weights)(router, points)[0].detach())
    settings = {"lambda_route": 0.5, "tau": 0.25, "lambda_balance": 0.1, "h_floor": 0.99 * LN2}
    total, parts = training.router_objective(class_weights, **settings)(router, points)
    assert set(parts) == {"cross_entropy", "lovasz", "route", "balance"} and parts["route"] > 0 and parts["balance"] > 0
    assert segmentation == pytest.approx(parts["cross_entropy"] + parts["lovasz"], rel=1e-5)
    assert float(total.detach()) == pytest.approx(segmentation + 0.5 * parts["route"] + 0.1 * parts["balance"], rel=1e-5)
    log_w = router.log_weights(points.inputs).detach()
    assert parts["route"] == pytest.approx(float(losses.routing_loss(log_w, points.log_q, points.target, 0.25)), rel=1e-6)
    assert parts["balance"] == pytest.approx(float(losses.balance_loss(log_w, points.range_bin, 5, 0.99 * LN2)), rel=1e-6)
    alone, _ = training.router_objective(class_weights, **{**settings, "lambda_route": 0.0, "lambda_balance": 0.0})(router, points)
    assert float(alone.detach()) == pytest.approx(segmentation, rel=1e-6)


def test_the_router_learns_which_expert_to_trust():
    torch.manual_seed(0)
    router = models.build("router")
    objective = training.router_objective(torch.ones(C), lambda_route=0.5, tau=1.0, lambda_balance=0.1, h_floor=0.5 * LN2)
    history = training.train(router, [str(n) for n in range(10)], lambda name: name, toy_points, objective, epochs=40,
                             frames_per_step=4, learning_rate=1e-2, weight_decay=1e-4, seed=0, workers=2,
                             log=lambda line: None)
    assert set(history[0]) >= {"loss", "cross_entropy", "lovasz", "route", "balance"}
    assert history[-1]["loss"] < 0.5 * history[0]["loss"] and history[-1]["route"] < 0.5 * history[0]["route"]
    points = training.labelled(toy_points("99"))                                  # a scan it has not seen
    for k in range(2):                                                            # each expert alone is right half the time
        assert 0.35 < float((points.log_q[:, k].argmax(dim=1) == points.target).float().mean()) < 0.65
    prob = training.predict(router, points)
    assert prob.dtype == torch.float64 and torch.allclose(prob.sum(dim=1), torch.ones(len(prob), dtype=torch.float64), atol=1e-6)
    assert float((prob.argmax(dim=1) == points.target).float().mean()) > 0.9
    weight_on_first = torch.exp(router.log_weights(points.inputs))[:, 0].detach()
    first_right = points.x[:, 38] > 0
    assert float(weight_on_first[first_right].mean()) > 0.8 and float(weight_on_first[~first_right].mean()) < 0.2


# ---------------------------------------------------------------------------- the summary of the weights

def test_the_routing_summary_counts_by_range_bin_and_by_outcome():
    summary = diagnostics.RoutingSummary([0, 10, 20, float("inf")], experts=("spunet", "cenet"), histogram_bins=4)
    target = torch.tensor([0, 0, 0, 0, 0, 0])
    said = torch.tensor([[0, 0], [0, 1], [0, 1], [1, 0], [1, 1], [0, 0]])          # per point: the class each expert names
    log_q = torch.log(torch.nn.functional.one_hot(said, 3).double() * 0.8 + 0.1)
    weights = torch.tensor([[0.5, 0.5], [0.9, 0.1], [0.3, 0.7], [0.2, 0.8], [0.6, 0.4], [1.0, 0.0]])
    range_bin = torch.tensor([0, 0, 1, 1, 2, 2])
    pred = torch.tensor([0, 0, 1, 0, 1, 0])                                        # the fused prediction
    summary.add(weights[:4], log_q[:4], target[:4], range_bin[:4], pred[:4])       # two scans
    summary.add(weights[4:], log_q[4:], target[4:], range_bin[4:], pred[4:])
    out = summary.result()
    assert out["experts"] == ["spunet", "cenet"] and out["points"] == 6
    assert out["mean_weight"] == pytest.approx({"spunet": 3.5 / 6, "cenet": 2.5 / 6})
    assert [b["points"] for b in out["range_bins"]] == [2, 2, 2] and out["range_bins"][2]["to_m"] is None
    assert out["range_bins"][0]["mean_weight"] == pytest.approx({"spunet": 0.7, "cenet": 0.3})
    assert out["range_bins"][1]["mean_weight"] == pytest.approx({"spunet": 0.25, "cenet": 0.75})
    assert list(out["outcomes"]) == ["both_right", "only_spunet_right", "only_cenet_right", "neither_right"]
    both, spunet, cenet, neither = out["outcomes"].values()
    assert [row["points"] for row in out["outcomes"].values()] == [2, 2, 1, 1]
    assert both["mean_weight"] == pytest.approx({"spunet": 0.75, "cenet": 0.25}) and both["fused_right"] == 1.0
    assert both["larger_weight_on"] == {"spunet": 0.5, "cenet": 0.0}               # equal weights count for neither
    assert spunet["mean_weight"] == pytest.approx({"spunet": 0.6, "cenet": 0.4}) and spunet["fused_right"] == 0.5
    assert spunet["larger_weight_on"] == {"spunet": 0.5, "cenet": 0.5} and spunet["share_of_points"] == pytest.approx(2 / 6)
    assert cenet["larger_weight_on"] == {"spunet": 0.0, "cenet": 1.0} and cenet["fused_right"] == 1.0
    assert neither["fused_right"] == 0.0
    assert out["weight_histogram"] == {"expert": "spunet", "edges": [0.0, 0.25, 0.5, 0.75, 1.0], "points": [1, 1, 2, 2]}
    empty = diagnostics.RoutingSummary([0, 10, float("inf")]).result()
    assert empty["points"] == 0 and empty["mean_weight"] == {"spunet": None, "cenet": None}
    with pytest.raises(ValueError, match="same points"):
        summary.add(weights[:3], log_q[:4], target[:4], range_bin[:4], pred[:4])


# ---------------------------------------------------------------------------- the script

FAR_M = 20.0
T = fusion_world.T


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["train_router.py", *map(str, argv)])
    return _common.run_masked(train_router.main)


def expert_with_a_weak_spot(expert, target, xyz, rng):
    """spunet is wrong beyond 20 m, cenet is wrong on its lost pixels; each is as sure when wrong as when right."""
    lost = rng.random(len(target)) < 0.25
    wrong = np.sqrt((xyz.astype(np.float64) ** 2).sum(axis=1)) >= FAR_M if expert == "spunet" else lost
    logits = rng.normal(0, 1, (len(target), C))
    labelled = target != 255
    said = np.where(wrong, (target + 1) % C, target)
    logits[np.flatnonzero(labelled), said[labelled]] += 6.0
    return logits, ({"lost_pixel": lost} if expert == "cenet" else {})


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three synthetic scans per split in which each expert has a weak spot the router's inputs show
    (the range, the lost-pixel flag). Returns (tmp, {role: frame names}, uploads, the common arguments)."""
    names, uploads, common = fusion_world.build(tmp_path, monkeypatch, expert_with_a_weak_spot)
    return tmp_path, names, uploads, common


def dev_scores(tmp, names) -> dict:
    """mIoU on the dev scans of each expert alone and of their plain average at the temperatures."""
    evaluators = {name: metrics.Evaluator() for name in ("spunet", "cenet", "mean")}
    for name in names["router_dev"]:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        keep = frame.target != metrics.IGNORE
        logps = [logp[keep] for logp in frame.logps]
        for expert, logp in zip(dumps.EXPERTS, logps):
            evaluators[expert].add(frame.target[keep], frame.xyz[keep], prob=fusion.probabilities(logp))
        evaluators["mean"].add(frame.target[keep], frame.xyz[keep],
                               prob=fusion.mean_of_probabilities(logps, [T["spunet"], T["cenet"]]))
    return {name: evaluator.summary()["miou"] for name, evaluator in evaluators.items()}


def test_points_of_a_frame_carry_what_the_router_reads(world):
    tmp, names, _, common = world
    frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(names["router_train"][0]))
    stats = json.loads((tmp / "feature_stats.json").read_text())
    points = training.points_of(frame, [T["spunet"], T["cenet"]], training.Standardiser.from_stats(stats, "cpu"), "cpu")
    tempered = features.tempered([torch.from_numpy(x) for x in frame.logps], [T["spunet"], T["cenet"]])
    assert torch.equal(points.log_q[:, 0], tempered[0]) and torch.equal(points.log_q[:, 1], tempered[1])
    assert np.array_equal(points.range_bin.numpy(), metrics.range_bin(frame.xyz, list(training.range_edges())))
    raw = features.compute(tempered, torch.from_numpy(frame.xyz), torch.from_numpy(frame.intensity),
                           torch.from_numpy(frame.lost_pixel))
    assert torch.allclose(points.inputs, features.standardise(raw, stats["mean"], stats["std"]))
    kept = training.labelled(points)
    keep = torch.from_numpy(frame.target != 255)
    assert 0 < len(kept.target) < len(points.target) and (kept.target != 255).all()
    assert torch.equal(kept.log_q, points.log_q[keep]) and torch.equal(kept.range_bin, points.range_bin[keep])


def test_a_router_run_on_samples_beats_both_experts_and_their_average(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    assert run(monkeypatch, "--lambda-route", 0.5, "--tau", 1, *common, "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    folder = tmp / "results" / "router" / "runs" / "router-lambda0.5-tau1-seed0"
    report = json.loads((folder / "report.json").read_text())
    assert report["sample_only"] is True and report["method"] == "router" and report["parameters"] == 5_186
    recipe = report["recipe"]
    assert (recipe["lambda_route"], recipe["tau"], recipe["lambda_balance"]) == (0.5, 1.0, 0.1)
    assert recipe["h_floor"] == pytest.approx(0.5 * LN2) and recipe["range_bin_edges_m"] == [0, 10, 20, 30, 40]
    assert recipe["train_frames"] == 3 and recipe["temperatures"] == T and recipe["method"] == "router"
    assert len(report["history"]) == 30 and set(report["history"][0]) >= {"cross_entropy", "lovasz", "route", "balance"}
    assert report["history"][-1]["loss"] < report["history"][0]["loss"]
    # each expert is wrong in its weak spot and the average cannot tell which one to believe there; the router can
    alone = dev_scores(tmp, names)
    assert max(alone["spunet"], alone["cenet"]) < 0.8 and report["dev"]["miou"] > max(alone.values()) + 0.05
    routing = report["routing"]
    assert routing["points"] == report["dev"]["points"] and routing["experts"] == ["spunet", "cenet"]
    assert routing["mean_weight"]["spunet"] + routing["mean_weight"]["cenet"] == pytest.approx(1.0)
    assert sum(row["points"] for row in routing["outcomes"].values()) == routing["points"]
    assert sum(routing["weight_histogram"]["points"]) == routing["points"]
    only_spunet, only_cenet = routing["outcomes"]["only_spunet_right"], routing["outcomes"]["only_cenet_right"]
    assert only_spunet["larger_weight_on"]["spunet"] > 0.9 and only_spunet["fused_right"] > 0.9
    assert only_cenet["larger_weight_on"]["cenet"] > 0.9 and only_cenet["fused_right"] > 0.9
    saved = torch.load(folder / "model.pt", weights_only=False)
    assert saved["method"] == "router" and saved["recipe_sha256"] == report["recipe_sha256"]
    models.build("router").load_state_dict(saved["state_dict"])
    assert np.load(folder / "dev_frame_confusions.npy").sum() == report["dev"]["points"]
    assert uploads == [] and "a run on samples is never uploaded" in out
    assert "run router-lambda0.5-tau1-seed0: router, lambda_route 0.5, tau 1, lambda_balance 0.1, seed 0" in out
    assert "route " in out and "balance " in out and "mean weight per expert" in out and "only spunet right:" in out


def test_a_real_router_run_is_uploaded_once_and_reported_when_repeated(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    common = fusion_world.make_real(tmp, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp, monkeypatch, uploads)
    assert run(monkeypatch, "--lambda-route", 0.1, "--tau", 0.25, "--seed", 2, *common) == 0
    out = capsys.readouterr().out
    name = "router-lambda0.1-tau0.25-seed2"
    wanted = [f"router/runs/{name}/{file}" for file in ("dev_frame_confusions.npy", "model.pt", "report.json")]
    assert uploads == [("checkpoints", wanted)] and f"uploaded to the checkpoint repo under router/runs/{name}/" in out
    first = json.loads((repo / f"router/runs/{name}/report.json").read_text())
    assert first["sample_only"] is False and first["seed"] == 2

    assert run(monkeypatch, "--lambda-route", 0.1, "--tau", 0.25, "--seed", 2, *common) == 0     # the cell runs again
    out = capsys.readouterr().out
    assert "is already in the checkpoint repo" in out and "nothing was trained" in out and len(uploads) == 1
    assert "mean weight per expert" in out and "only cenet right:" in out
    # the same name with other settings is refused; other settings get another name by themselves
    assert run(monkeypatch, "--lambda-route", 0.1, "--tau", 1, "--seed", 2, "--run", name, *common) == 1
    assert "another recipe (different: ['tau'])" in capsys.readouterr().out and len(uploads) == 1
    assert run(monkeypatch, "--lambda-route", 0.1, "--tau", 0.25, "--seed", 2, "--lambda-balance", 0, "--epochs", 1, *common) == 0
    assert uploads[-1][1][0].startswith("router/runs/router-lambda0.1-tau0.25-balance0-seed2/") and len(uploads) == 2


def test_settings_that_make_no_sense_are_refused(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    for bad in (("--lambda-route", -1, "--tau", 1), ("--lambda-route", 0.5, "--tau", 0),
                ("--lambda-route", 0.5, "--tau", 1, "--balance-floor", 2)):
        assert run(monkeypatch, *bad, *common, "--frames-per-role", 3) == 1
        assert "STOP: --lambda-route and --lambda-balance must not be negative" in capsys.readouterr().out
    assert not (tmp / "results" / "router" / "runs").exists() and uploads == []


def test_the_grid_job_trains_real_runs_and_shows_them_together(world, monkeypatch, capsys):
    """scripts/router_grid.py with the training script behind it: the command lines it issues are accepted, the
    runs get the names it looks for, and its tables read the reports as they are really written."""
    tmp, names, uploads, common = world
    common = fusion_world.make_real(tmp, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp, monkeypatch, uploads)

    def launch(command):   # the job starts one process per run; here the same command line runs in this process
        assert command[:2] == [sys.executable, str(router_grid.TRAIN)]
        return run(monkeypatch, *command[2:], *common, "--epochs", 1)

    monkeypatch.setattr(router_grid, "launch", launch)
    monkeypatch.setattr(sys, "argv", ["router_grid.py", "--seeds", "0"])
    assert _common.run_masked(router_grid.main) == 0
    out = capsys.readouterr().out
    wanted = [run_["name"] for run_ in runs.grid((0,))]
    assert sorted(path.parent.name for path in repo.rglob("report.json")) == sorted(wanted) and len(uploads) == 6
    for run_ in runs.grid((0,)):
        recipe = json.loads((repo / runs.report_path(run_["name"])).read_text())["recipe"]
        assert (recipe["lambda_route"], recipe["tau"], recipe["seed"]) == (run_["lambda_route"], run_["tau"], 0)
        assert recipe["lambda_balance"] == runs.LAMBDA_BALANCE
        assert f"=== grid: {run_['name']} stored after " in out
    assert "6 runs, 0 in the checkpoint repo, 6 not yet" in out and "6 of 6 runs are in the checkpoint repo" in out
    lines = out[out.index("=== the router grid on router_dev"):].splitlines()      # the tables, after the six trainings
    stored = json.loads((repo / runs.report_path("router-lambda1-tau0.25-seed0")).read_text())
    row = next(line for line in lines if line.startswith("  router, lambda_route 1, tau 0.25 "))
    assert row.split("|")[1] == f"{100 * stored['dev']['miou']:8.2f} " and row.split("|")[2] == row.split("|")[1] + "   0.00 "
    assert len([line for line in lines if line.startswith("  router, lambda_route ")]) == 6
    for label in ("0-10 m", "40+ m", "30 m and more", "car", "traffic-sign", "mean weight on spunet, all points",
                  "mean weight on spunet, 40+ m", "only spunet right: larger weight on spunet, %",
                  "only cenet right: mean weight on cenet", "neither right: fused prediction right, %",
                  "L (all terms, weighted), last epoch", "L_route, first epoch", "L_bal, largest of any epoch and any seed"):
        cells = next(line for line in lines if line.startswith(f"  {label} ")).split()[-6:]
        assert len(cells) == 6 and all(cell == "n/a" or float(cell) >= 0 for cell in cells), label
    weight = next(line for line in lines if line.startswith("  mean weight on spunet, all points ")).split()[-2]
    assert float(weight) == pytest.approx(stored["routing"]["mean_weight"]["spunet"], abs=6e-4)
    assert "highest mean mIoU: lambda_route " in out
    assert "the stacking baselines do not have all seeds in the checkpoint repo" in out

    monkeypatch.setattr(sys, "argv", ["router_grid.py", "--seeds", "0"])
    assert _common.run_masked(router_grid.main) == 0 and len(uploads) == 6        # started again: nothing is trained
    assert "=== grid: run" not in capsys.readouterr().out


# ---------------------------------------------------------------------------- the RQ2 ablations (PLAN §10)

def test_a_router_without_a_group_of_inputs_reads_only_the_other_columns():
    torch.manual_seed(0)
    full = models.build("router")
    assert full.columns is None
    for group, count, parameters in (("geometry", 9, 4_930), ("uncertainty", 5, 4_674)):
        columns = features.columns_without(group)
        router = models.build("router", columns=columns)
        assert router.columns == columns and router.net[0].in_features == count
        assert models.parameter_count(router) == (count * 64 + 64) + (64 * 64 + 64) + (64 * 2 + 2) == parameters
        torch.nn.init.normal_(router.net[-1].weight, std=1.0)
        s = torch.randn(50, 13)
        changed = s.clone()
        left_out = [c for c in range(13) if c not in columns]
        changed[:, left_out] = torch.randn(50, len(left_out)) * 100       # what it does not read cannot change its weights
        assert torch.equal(router.log_weights(s), router.log_weights(changed))
        changed[:, columns[0]] += 1.0                                       # what it reads does
        assert not torch.allclose(router.log_weights(s), router.log_weights(changed))
        assert torch.equal(router.log_weights(s), router.net(s[:, columns]).log_softmax(dim=1))
    for bad in ([], [0, 0], [13], [-1]):
        with pytest.raises(ValueError, match="distinct indices"):
            models.Router(columns=bad)
    with pytest.raises(ValueError, match="takes no options"):
        models.build("stacking", columns=[0, 1])


def unit_stats_file(tmp, names):
    """The input statistics of the training scans at T = 1, as scripts/fit_feature_stats.py --unit-temperatures writes them."""
    inputs, log_q = features.Statistics(), features.Statistics(size=38)
    for name in names["router_train"]:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        tempered = features.tempered([torch.from_numpy(x) for x in frame.logps], [1.0, 1.0])
        inputs.add(features.compute(tempered, torch.from_numpy(frame.xyz), torch.from_numpy(frame.intensity),
                                    torch.from_numpy(frame.lost_pixel)))
        log_q.add(features.log_q_table(tempered))
    path = tmp / "feature_stats_t1.json"
    path.write_text(json.dumps({"sample_only": True, "features": list(features.NAMES), **inputs.result(),
                                "log_q": log_q.result(), "temperatures": {"spunet": 1.0, "cenet": 1.0},
                                "unit_temperatures": True, "sources": fusion_world.SOURCE}))
    return path


def without(common: tuple, *options: str) -> tuple:
    """The common arguments without the given options and their values."""
    out, skip = [], False
    for value in common:
        if skip:
            skip = False
        elif value in options:
            skip = True
        else:
            out.append(value)
    return tuple(out)


def sha256(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_ablation_settings_of_a_router_run_show_in_its_recipe_and_its_name(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    assert run(monkeypatch, "--lambda-route", 1, "--tau", 1, "--without", "geometry", *common, "--frames-per-role", 3,
               "--epochs", 2) == 0
    out = capsys.readouterr().out
    folder = tmp / "results" / "router" / "runs" / "router-lambda1-tau1-without-geometry-seed0"
    report = json.loads((folder / "report.json").read_text())
    recipe = report["recipe"]
    assert report["parameters"] == 4_930 and recipe["model"].startswith("MLP 9 -> 64 -> 64 -> 2")
    assert recipe["without"] == "geometry" and recipe["inputs"] == [features.NAMES[c] for c in features.columns_without("geometry")]
    assert "lost_pixel" in recipe["inputs"] and "range_m" not in recipe["inputs"] and "unit_temperatures" not in recipe
    assert "without the geometry inputs (9 inputs)" in out
    saved = torch.load(folder / "model.pt", weights_only=False)
    models.build("router", columns=features.columns_without("geometry")).load_state_dict(saved["state_dict"])
    assert report["routing"]["points"] == report["dev"]["points"]

    # T = 1: no temperature file is read, and the statistics must be the ones at T = 1
    unit = without(common, "--temperatures", "--feature-stats")
    assert run(monkeypatch, "--lambda-route", 1, "--tau", 1, "--unit-temperatures", *unit, "--feature-stats",
               tmp / "feature_stats.json", "--frames-per-role", 3, "--epochs", 2) == 1
    text = capsys.readouterr().out
    assert "STOP: " in text and "the ones in use are {'spunet': 1.0, 'cenet': 1.0}" in text
    assert run(monkeypatch, "--lambda-route", 1, "--tau", 1, "--unit-temperatures", *common, "--frames-per-role", 3) == 1
    assert "STOP: --temperatures has no use with --unit-temperatures" in capsys.readouterr().out
    stats = unit_stats_file(tmp, names)
    assert run(monkeypatch, "--lambda-route", 1, "--tau", 1, "--unit-temperatures", *unit, "--feature-stats", stats,
               "--frames-per-role", 3, "--epochs", 2) == 0
    out = capsys.readouterr().out
    report = json.loads((tmp / "results" / "router" / "runs" / "router-lambda1-tau1-temperature1-seed0" / "report.json").read_text())
    recipe = report["recipe"]
    assert recipe["temperatures"] == {"spunet": 1.0, "cenet": 1.0} and recipe["unit_temperatures"] is True
    assert report["parameters"] == 5_186 and "without" not in recipe and "T = 1 for both experts" in out
    assert recipe["feature_stats_sha256"] == sha256(stats)
    # the fused prediction is that of the experts at T = 1: an untrained router (both weights 1/2) scores like their average
    assert run(monkeypatch, "--lambda-route", 1, "--tau", 1, "--unit-temperatures", *unit, "--feature-stats", stats,
               "--frames-per-role", 3, "--epochs", 1, "--learning-rate", 0, "--run", "untrained-t1") == 0
    capsys.readouterr()
    untrained = json.loads((tmp / "results" / "router" / "runs" / "untrained-t1" / "report.json").read_text())
    evaluator = metrics.Evaluator()
    for name in names["router_dev"]:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        keep = frame.target != metrics.IGNORE
        evaluator.add(frame.target[keep], frame.xyz[keep],
                      prob=fusion.mean_of_probabilities([logp[keep] for logp in frame.logps], [1.0, 1.0]))
    assert untrained["dev"]["miou"] == pytest.approx(evaluator.summary()["miou"], abs=1e-9)

    # a run with the plan's settings has none of the ablation entries in its recipe, so stored runs keep their recipe
    assert run(monkeypatch, "--lambda-route", 1, "--tau", 1, *common, "--frames-per-role", 3, "--epochs", 1) == 0
    capsys.readouterr()
    plain = json.loads((tmp / "results" / "router" / "runs" / "router-lambda1-tau1-seed0" / "report.json").read_text())["recipe"]
    assert not {"without", "inputs", "unit_temperatures"} & set(plain) and plain["model"].startswith("MLP 13 -> 64")
    with pytest.raises(SystemExit):                                         # argparse refuses an unknown group
        run(monkeypatch, "--lambda-route", 1, "--tau", 1, "--without", "colour", *common, "--frames-per-role", 3)
    assert uploads == []


def test_the_ablation_job_trains_real_runs_and_shows_them_beside_the_router_of_gate_2(world, monkeypatch, capsys):
    """scripts/ablations.py with the real scripts behind it: the command lines it issues are accepted, the statistics
    at T = 1 are computed and used, the runs get the names it looks for, and its tables read the real reports."""
    from scripts import ablations, fit_feature_stats, gate2
    tmp, names, uploads, common = world
    common = fusion_world.make_real(tmp, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp, monkeypatch, uploads)
    (repo / "router").mkdir(parents=True)
    (repo / gate2.STORED).write_text(json.dumps({"choices": {"router": {"lambda_route": 1.0, "tau": 1.0}}}))
    for tau in runs.TAU:                                          # the grid's runs at lambda_route 1, seed 0
        assert run(monkeypatch, "--lambda-route", 1, "--tau", tau, *common, "--epochs", 1) == 0
    capsys.readouterr()

    def launch(command):   # the job starts one process per script; here the same command line runs in this process
        if command[1] == str(ablations.FIT_STATS):
            monkeypatch.setattr(sys, "argv", ["fit_feature_stats.py", *map(str, [*command[2:], "--dumps", tmp / "dumps",
                                                                                 "--data-root", tmp / "data", "--workers", 2])])
            return _common.run_masked(fit_feature_stats.main)
        assert command[1] == str(ablations.TRAIN)
        given = without(common, "--temperatures", "--feature-stats") if "--unit-temperatures" in command else common
        return run(monkeypatch, *command[2:], *given, "--epochs", 1)

    monkeypatch.setattr(ablations, "launch", launch)
    monkeypatch.setattr(sys, "argv", ["ablations.py", "--seeds", "0"])
    assert _common.run_masked(ablations.main) == 0
    out = capsys.readouterr().out
    plan = runs.ablations(1.0, 1.0, (0,))
    for item in plan:
        stored = json.loads((repo / runs.report_path(item["name"])).read_text())
        assert stored["sample_only"] is False and stored["recipe"]["seed"] == 0, item["name"]
        assert f"=== ablations: {item['name']} stored after " in out
    recipes = {item["ablation"]: json.loads((repo / runs.report_path(item["name"])).read_text())["recipe"] for item in plan}
    assert recipes["lambda_route 0 (no L_route)"]["lambda_route"] == 0
    assert recipes["lambda_balance 0 (no L_bal)"]["lambda_balance"] == 0
    assert recipes["without the uncertainty inputs"]["inputs"] == ["range_m", "elevation_rad", "intensity", "log_density",
                                                                   "lost_pixel"]
    assert recipes["T_k = 1"]["temperatures"] == {"spunet": 1.0, "cenet": 1.0}
    assert [recipes[f"tau {t:g}"]["tau"] for t in runs.TAU_SWEEP] == list(runs.TAU_SWEEP)
    t1 = json.loads((repo / "router" / "feature_stats_t1.json").read_text())
    assert t1["sample_only"] is False and t1["temperatures"] == {"spunet": 1.0, "cenet": 1.0}
    assert recipes["T_k = 1"]["feature_stats_sha256"] == sha256(repo / "router" / "feature_stats_t1.json")
    assert "9 runs, 0 in the checkpoint repo, 9 not yet" in out and "9 of 9 runs are in the checkpoint repo" in out
    main_report = json.loads((repo / runs.report_path("router-lambda1-tau1-seed0")).read_text())
    lines = out[out.index("=== the RQ2 ablations on router_dev"):].splitlines()
    main_row = next(line for line in lines if line.startswith("  router of Gate 2 "))
    assert main_row.split("|")[1] == f"{100 * main_report['dev']['miou']:8.2f} "
    for item in plan:
        line = next(line for line in lines if line.startswith(f"  {item['ablation']} ") and "|" in line)
        stored = json.loads((repo / runs.report_path(item["name"])).read_text())
        assert line.split("|")[1] == f"{100 * stored['dev']['miou']:8.2f} "
        difference = 100 * (stored["dev"]["miou"] - main_report["dev"]["miou"])
        assert line.split("|")[3].split()[0] == f"{difference:+.2f}"
    sweep = out[out.index("the tau sweep at lambda_route 1"):].splitlines()[1:7]
    assert [line.split()[1] for line in sweep] == ["0.1", "0.25", "0.5", "1", "2", "4"]
    for label in ("0-10 m", "car", "mean weight on spunet, all points", "only cenet right: larger weight on cenet, %"):
        cells = next(line for line in lines if line.startswith(f"  {label} ")).split()[-6:]
        assert len(cells) == 6 and all(cell == "n/a" or float(cell) >= 0 for cell in cells), label

    count = len(uploads)
    monkeypatch.setattr(sys, "argv", ["ablations.py", "--seeds", "0"])
    assert _common.run_masked(ablations.main) == 0 and len(uploads) == count     # started again: nothing is trained
