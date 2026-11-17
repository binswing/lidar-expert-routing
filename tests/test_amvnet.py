"""Baseline 7, AMVNet-style refinement: router/neighbours.py, the head in router/models.py, the points it reads
(router/training.py) and scripts/train_amvnet.py (docs/PLAN.md §8). Made-up data only."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import fusion_world  # noqa: E402  (tests/fusion_world.py)
from eval import metrics  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from router import data, fusion, models, neighbours, training  # noqa: E402
from scripts import _common, train_amvnet  # noqa: E402

C = fusion_world.C


# ---------------------------------------------------------------------------- router/neighbours.py

def test_the_nearest_points_are_those_a_full_search_finds():
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(400, 3)) * [10, 10, 1]
    rows = np.sort(rng.choice(400, size=60, replace=False))
    found = neighbours.nearest(xyz, rows, k=15)
    distance = np.linalg.norm(xyz[rows][:, None, :] - xyz[None, :, :], axis=2)
    distance[np.arange(60), rows] = np.inf                       # the point itself is no neighbour
    assert found.shape == (60, 15) and found.dtype == np.int64
    assert np.array_equal(found, np.argsort(distance, axis=1)[:, :15])   # the same points, nearest first
    assert neighbours.nearest(xyz, np.zeros(0, dtype=np.int64)).shape == (0, 15)
    with pytest.raises(ValueError):
        neighbours.nearest(xyz[:15], np.array([0]))


def test_points_at_the_same_place_are_neighbours_but_the_point_itself_never_is():
    rng = np.random.default_rng(1)
    for copies in (5, 30):                                       # fewer, and more, copies than k + 1
        xyz = np.concatenate([np.zeros((copies, 3)), rng.normal(size=(100, 3)) + 5])
        found = neighbours.nearest(xyz, np.arange(copies), k=15)
        assert found.shape == (copies, 15)
        for row, index in enumerate(found):
            assert row not in index and len(set(index)) == 15
            assert set(index[:min(copies - 1, 15)]) <= set(range(copies))   # the copies come first


def test_a_point_is_disputed_when_the_two_distributions_point_in_different_directions():
    same = np.array([[0.7, 0.2, 0.1]])
    other = np.array([[0.1, 0.2, 0.7]])
    assert neighbours.cosine(same, same)[0] == pytest.approx(1.0)
    assert not neighbours.disputed([same, same])[0] and neighbours.disputed([same, other])[0]
    near = np.array([[0.6, 0.4, 0.0]])
    assert 0.85 < neighbours.cosine(same, near)[0] and not neighbours.disputed([same, near])[0]
    with pytest.raises(ValueError):
        neighbours.disputed([same])
    # the test is made at the temperatures: flattening both distributions brings them closer
    logp = [np.log(np.array([[0.9, 0.05, 0.05]])), np.log(np.array([[0.05, 0.9, 0.05]]))]
    plain = neighbours.cosine(*(neighbours.probabilities(lp, 1.0) for lp in logp))[0]
    flat = neighbours.cosine(*(neighbours.probabilities(lp, 20.0) for lp in logp))[0]
    assert plain < 0.85 < flat


def scan(n: int = 300, seed: int = 0) -> data.Frame:
    """A made-up scan in which the experts disagree on about a third of the points."""
    rng = np.random.default_rng(seed)
    logit = rng.normal(0, 1, (n, C)) * 3
    other = logit.copy()
    swap = rng.random(n) < 0.35
    other[swap] = rng.normal(0, 1, (int(swap.sum()), C)) * 3
    logps = [(lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))).astype(np.float16) for lg in (logit, other)]
    target = rng.integers(0, C, n).astype(np.uint8)
    target[rng.random(n) < 0.2] = 255
    return data.Frame(8, 0, (rng.normal(size=(n, 3)) * [10, 10, 1]).astype(np.float32), rng.random(n).astype(np.float32),
                      target, logps, np.zeros(n, dtype=bool))


def standardiser() -> training.Standardiser:
    return training.Standardiser(torch.zeros(13), torch.ones(13), torch.zeros(38), torch.ones(38))


def test_a_frame_gets_its_disputed_points_in_order_and_the_points_carry_the_heads_inputs():
    frame = scan()
    temperatures = [2.0, 1.5]
    found = neighbours.of_frame(frame.xyz, frame.logps, temperatures)
    probs = [neighbours.probabilities(logp, t) for logp, t in zip(frame.logps, temperatures)]
    assert np.array_equal(found.rows, np.flatnonzero(neighbours.disputed(probs)))
    assert 0 < len(found.rows) < len(frame.xyz) and found.index.shape == (len(found.rows), 15)
    frame.neighbours = found
    points = training.points_of(frame, temperatures, standardiser(), "cpu")
    rows = found.rows
    assert points.head.tolist() == np.isin(np.arange(len(frame.xyz)), rows).tolist()
    q = torch.exp(points.log_q)
    assert points.head_input.shape == (len(rows), 42) and points.neighbour_input.shape == (len(rows), 15, 41)
    i, row = 3, rows[3]
    assert torch.allclose(points.head_input[i, :19], q[row, 0]) and torch.allclose(points.head_input[i, 19:38], q[row, 1])
    assert torch.allclose(points.head_input[i, 38:41], torch.from_numpy(frame.xyz[row]) / 10)
    assert points.head_input[i, 41] == pytest.approx(float(frame.intensity[row]))
    j = found.index[i, 4]
    assert torch.allclose(points.neighbour_input[i, 4, :38], q[j].flatten())
    assert torch.allclose(points.neighbour_input[i, 4, 38:], torch.from_numpy(frame.xyz[j] - frame.xyz[row]))
    # keeping the labelled points keeps the head's inputs of the labelled disputed points, in the same order
    kept = training.labelled(points)
    labelled_rows = [r for r in rows if frame.target[r] != 255]
    assert int(kept.head.sum()) == len(labelled_rows) == len(kept.head_input) == len(kept.neighbour_input)
    position = {r: n for n, r in enumerate(rows)}
    expected = torch.stack([points.head_input[position[r]] for r in labelled_rows])
    assert torch.equal(kept.head_input, expected)
    with pytest.raises(ValueError, match="increasing order"):
        frame.neighbours = neighbours.Neighbours(rows[::-1].copy(), found.index[::-1].copy())
        training.points_of(frame, temperatures, standardiser(), "cpu")


def test_the_head_replaces_the_geometric_mean_on_the_disputed_points_only():
    frame = scan(seed=2)
    frame.neighbours = neighbours.of_frame(frame.xyz, frame.logps, [1.0, 1.0])
    points = training.labelled(training.points_of(frame, [1.0, 1.0], standardiser(), "cpu"))
    torch.manual_seed(0)
    model = models.build("amvnet")
    assert models.parameter_count(model) == (41 * 64 + 64) + (64 * 64 + 64) + (106 * 19 + 19) == 8_881
    out = model.log_prob(points)
    geometric = torch.log_softmax(points.base, dim=1)
    assert torch.allclose(out[~points.head], geometric[~points.head])
    assert torch.allclose(out[points.head], model.head(points.head_input, points.neighbour_input))
    # the head as PLAN section 8 describes it: a shared MLP over each neighbour, the largest value of every feature
    # over the 15 neighbours, then one linear layer on the point's inputs and those 64 values
    i = 5
    each = torch.stack([model.shared(points.neighbour_input[i, j]) for j in range(15)])
    manual = torch.log_softmax(model.fc(torch.cat([points.head_input[i], each.max(dim=0).values])), dim=0)
    assert torch.allclose(model.head(points.head_input, points.neighbour_input)[i], manual, atol=1e-6)
    order = torch.randperm(15)                                   # the order of the neighbours does not matter
    assert torch.allclose(model.head(points.head_input, points.neighbour_input[:, order]),
                          model.head(points.head_input, points.neighbour_input), atol=1e-6)
    assert torch.allclose(torch.exp(out).sum(dim=1), torch.ones(len(out)), atol=1e-5)
    stored = [frame.logps[k][frame.target != 255] for k in range(2)]
    assert np.allclose(torch.exp(geometric).numpy(), fusion.mean_of_log_probabilities(stored), atol=1e-3)
    with pytest.raises(ValueError, match="needs the disputed points"):
        model.log_prob(training.labelled(training.points_of(scan(), [1.0, 1.0], standardiser(), "cpu")))


@pytest.mark.filterwarnings("ignore:Detected call of `lr_scheduler.step\(\)` before:UserWarning")   # no step ever trains here
def test_a_step_without_any_disputed_labelled_point_changes_nothing_and_does_not_fail():
    frame = scan(seed=3)
    frame.logps = [frame.logps[0], frame.logps[0].copy()]         # the experts agree everywhere
    frame.neighbours = neighbours.of_frame(frame.xyz, frame.logps, [1.0, 1.0])
    assert len(frame.neighbours.rows) == 0
    torch.manual_seed(0)
    model = models.build("amvnet")
    before = [p.detach().clone() for p in model.parameters()]
    training.train(model, ["a", "b"], lambda name: frame, lambda f: training.points_of(f, [1.0, 1.0], standardiser(), "cpu"),
                   training.segmentation_objective(torch.ones(19)), epochs=2, frames_per_step=2, learning_rate=0.01,
                   weight_decay=0.0, seed=0, workers=1, log=lambda line: None)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))


# ---------------------------------------------------------------------------- scripts/train_amvnet.py

BUILDING, VEGETATION = 12, 14


def each_wrong_on_one_class(expert, target, xyz, rng):
    """spunet takes vegetation for the next class, cenet takes building for the next class; both are sure."""
    logits = rng.normal(0, 1, (len(target), C))
    labelled = target != 255
    wrong = target == (VEGETATION if expert == "spunet" else BUILDING)
    said = np.where(wrong, (target + 1) % C, target)
    logits[np.flatnonzero(labelled), said[labelled]] += 6.0
    return logits, ({"lost_pixel": np.zeros(len(target), dtype=bool)} if expert == "cenet" else {})


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["train_amvnet.py", *map(str, argv)])
    return _common.run_masked(train_amvnet.main)


@pytest.fixture
def world(tmp_path, monkeypatch):
    names, uploads, common = fusion_world.build(tmp_path, monkeypatch, each_wrong_on_one_class)
    return tmp_path, names, uploads, common


def dev_miou(tmp, names, combine) -> float:
    evaluator = metrics.Evaluator()
    for name in names["router_dev"]:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        keep = frame.target != metrics.IGNORE
        evaluator.add(frame.target[keep], frame.xyz[keep], prob=combine([logp[keep] for logp in frame.logps]))
    return evaluator.summary()["miou"]


def test_a_run_on_samples_learns_whom_to_believe_on_the_disputed_points(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    assert run(monkeypatch, *common, "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    report = json.loads((tmp / "results" / "router" / "runs" / "amvnet-seed0" / "report.json").read_text())
    assert report["sample_only"] is True and report["method"] == "amvnet" and report["parameters"] == 8_881
    recipe = report["recipe"]
    assert (recipe["agreement"], recipe["neighbours"], recipe["xyz_scale_m"]) == (0.85, 15, 10.0)
    assert "max-pool" in recipe["model"] and "only the disputed points carry a gradient" in recipe["loss"]
    scale = [fusion_world.T["spunet"], fusion_world.T["cenet"]]
    alone = {expert: dev_miou(tmp, names, lambda logps, k=k: fusion.probabilities(logps[k], scale[k]))
             for k, expert in enumerate(dumps.EXPERTS)}
    geometric = dev_miou(tmp, names, lambda logps: fusion.mean_of_log_probabilities(logps, scale))
    assert max(alone.values()) < 0.9 and report["dev"]["miou"] > max(*alone.values(), geometric) + 0.05
    disputed = report["disputed"]
    assert disputed["points"] > 0 and 0 < disputed["share_of_points"] < 1
    assert disputed["right_with_head"] > disputed["right_with_geometric_mean"] + 0.2
    assert uploads == [] and "disputed points (cosine similarity of the experts below 0.85)" in out and out.isascii()
    assert "disputed points of the 3 training scans and their 15 nearest neighbours found in" in out


def test_a_real_run_is_uploaded_once_and_reported_when_repeated(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    common = fusion_world.make_real(tmp, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp, monkeypatch, uploads)
    assert run(monkeypatch, *common, "--seed", 1, "--epochs", 2) == 0
    wanted = [f"router/runs/amvnet-seed1/{file}" for file in ("dev_frame_confusions.npy", "model.pt", "report.json")]
    assert uploads == [("checkpoints", wanted)]
    assert json.loads((repo / "router/runs/amvnet-seed1/report.json").read_text())["sample_only"] is False
    capsys.readouterr()
    assert run(monkeypatch, *common, "--seed", 1, "--epochs", 2) == 0
    out = capsys.readouterr().out
    assert "is already in the checkpoint repo" in out and "disputed points" in out and len(uploads) == 1
