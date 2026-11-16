"""Stacking baselines: router/losses.py, models.py, training.py and scripts/train_stacking.py (PLAN §7, §8)."""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import synthetic_scans as synthetic  # noqa: E402  (tests/synthetic_scans.py)
from eval import metrics  # noqa: E402
from protocol import class_weights, compact, dumps, splits  # noqa: E402
from router import data, features, losses, models, training  # noqa: E402
from scripts import _common, hf_store, train_stacking  # noqa: E402

C = 19


# ---------------------------------------------------------------------------- the loss

def lovasz_by_definition(prob: np.ndarray, target: np.ndarray) -> float:
    """The Lovasz extension written out with sets: add the points one by one, largest error first, and weight
    each error with the growth of the Jaccard loss 1 - |G minus S| / |G or S| (G: the class, S: mispredicted points)."""
    per_class = []
    for class_id in np.unique(target):
        truth = target == class_id
        errors = np.abs(truth.astype(float) - prob[:, class_id])
        order = np.argsort(-errors, kind="stable")
        ground, wrong, before, total = set(np.flatnonzero(truth)), set(), 0.0, 0.0
        for index in order:
            wrong.add(int(index))
            jaccard_loss = 1.0 - len(ground - wrong) / len(ground | wrong)
            total += errors[index] * (jaccard_loss - before)
            before = jaccard_loss
        per_class.append(total)
    return float(np.mean(per_class))


def test_lovasz_softmax_is_the_lovasz_extension_of_the_jaccard_loss():
    rng = np.random.default_rng(0)
    for n, classes in ((1, 3), (7, 3), (40, 5), (200, 19)):
        prob = rng.dirichlet(np.ones(classes), n)
        target = rng.integers(0, classes, n)
        ours = losses.lovasz_softmax(torch.from_numpy(prob), torch.from_numpy(target))
        assert float(ours) == pytest.approx(lovasz_by_definition(prob, target), abs=1e-12)


def test_for_hard_predictions_it_is_one_minus_iou_over_the_classes_present():
    rng = np.random.default_rng(1)
    target = rng.integers(0, 6, 500)                       # classes 6..18 never occur: they must not count
    pred = np.where(rng.random(500) < 0.7, target, rng.integers(0, C, 500))
    loss = losses.lovasz_softmax(torch.from_numpy(np.eye(C)[pred]), torch.from_numpy(target))
    iou = metrics.iou_per_class(metrics.confusion_matrix(target, pred, C))
    assert float(loss) == pytest.approx(float(np.nanmean(1 - iou)), abs=1e-12)
    perfect = losses.lovasz_softmax(torch.from_numpy(np.eye(C)[target]), torch.from_numpy(target))
    assert float(perfect) == 0.0


def test_the_cross_entropy_is_the_weighted_mean_of_the_points():
    generator = torch.Generator().manual_seed(2)
    log_prob = torch.log_softmax(torch.randn(300, C, generator=generator, dtype=torch.float64), dim=1)
    target = torch.randint(0, C, (300,), generator=generator)
    weights = torch.rand(C, generator=generator, dtype=torch.float64)
    weights[5] = 0.0                                       # like a class without any point in router_train
    ours = losses.weighted_cross_entropy(log_prob, target, weights)
    manual = sum(float(weights[y]) * -float(log_prob[i, y]) for i, y in enumerate(target.tolist())) / float(weights[target].sum())
    assert float(ours) == pytest.approx(manual, rel=1e-12)
    assert float(ours) == pytest.approx(float(torch.nn.functional.nll_loss(log_prob, target, weight=weights)), rel=1e-12)
    only_unweighted = losses.weighted_cross_entropy(log_prob[:4], torch.full((4,), 5), weights)
    assert float(only_unweighted) == 0.0                   # no weighted point: no loss, and no division by zero


def test_the_segmentation_loss_adds_both_parts_and_can_be_differentiated():
    generator = torch.Generator().manual_seed(3)
    logits = torch.randn(120, C, generator=generator, dtype=torch.float64, requires_grad=True)
    target = torch.randint(0, C, (120,), generator=generator)
    weights = torch.rand(C, generator=generator, dtype=torch.float64) + 0.1
    log_prob = torch.log_softmax(logits, dim=1)
    total, parts = losses.segmentation_loss(log_prob, target, weights)
    assert float(total.detach()) == pytest.approx(parts["cross_entropy"] + parts["lovasz"], rel=1e-12)
    assert parts["lovasz"] == pytest.approx(float(losses.lovasz_softmax(torch.exp(log_prob), target).detach()), rel=1e-12)
    total.backward()
    assert torch.isfinite(logits.grad).all() and float(logits.grad.abs().sum()) > 0
    # a step against the gradient lowers the loss
    lower, _ = losses.segmentation_loss(torch.log_softmax(logits.detach() - 0.5 * logits.grad, dim=1), target, weights)
    assert float(lower) < float(total.detach())
    with pytest.raises(ValueError):
        losses.lovasz_softmax(torch.exp(log_prob), target[:-1])


# ---------------------------------------------------------------------------- the models

def test_the_models_have_the_planned_shape():
    assert models.STACKING_INPUTS == 2 * 19 + 13 == 51 and models.METHODS == ("stacking", "stacking_residual")
    expected = (51 * 128 + 128) + (128 * 128 + 128) + (128 * 19 + 19)
    for method in models.METHODS:
        model = models.build(method)
        assert models.parameter_count(model) == expected == 25_619
        out = model(torch.randn(10, 51), torch.log_softmax(torch.randn(10, 19), dim=1))
        assert out.shape == (10, 19) and torch.allclose(torch.exp(out).sum(dim=1), torch.ones(10), atol=1e-6)
    with pytest.raises(ValueError, match="unknown method"):
        models.build("router")


def test_residual_stacking_starts_as_the_mean_of_log_probabilities():
    torch.manual_seed(0)
    x, log_q = torch.randn(50, 51), torch.log_softmax(torch.randn(2, 50, 19), dim=2)
    base = log_q.mean(dim=0)
    residual, plain = models.build("stacking_residual"), models.build("stacking")
    baseline_3 = torch.log_softmax(base, dim=1)            # softmax of the mean log-probability
    assert torch.allclose(residual(x, base), baseline_3, atol=1e-6)
    assert not torch.allclose(plain(x, base), baseline_3, atol=1e-2)
    assert torch.equal(plain(x, base), plain(x, torch.zeros_like(base)))    # plain stacking ignores the base
    torch.manual_seed(7)
    first = models.build("stacking")
    torch.manual_seed(7)
    second = models.build("stacking")
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))


# ---------------------------------------------------------------------------- the training loop

def toy_points(name: str) -> training.Points:
    """A scan whose class can be read from three columns of x; some points are unlabeled."""
    generator = torch.Generator().manual_seed(int(name))
    x = torch.randn(400, 51, generator=generator)
    target = x[:, :3].argmax(dim=1)
    target[torch.rand(400, generator=generator) < 0.1] = 255
    return training.Points(x, torch.full((400, 19), -np.log(19.0)), target)


def run_toy(seed: int = 0, **changes):
    torch.manual_seed(seed)
    model = models.build("stacking")
    settings = {"epochs": 40, "frames_per_step": 4, "learning_rate": 1e-2, "weight_decay": 1e-4, "seed": seed, "workers": 2,
                "log": lambda line: None, **changes}
    names = [str(n) for n in range(10)]                     # 10 frames, 4 per step: the last step of an epoch has 2
    history = training.train(model, names, lambda name: name, toy_points, torch.ones(19), **settings)
    return model, history


def test_training_learns_the_toy_problem_and_keeps_the_last_model():
    model, history = run_toy()
    assert [record["epoch"] for record in history] == list(range(1, 41)) and all(r["frames"] == 10 for r in history)
    assert history[-1]["loss"] < 0.5 * history[0]["loss"]
    assert history[-1]["learning_rate_at_end"] == pytest.approx(0.0, abs=1e-12)      # the cosine schedule ends at 0
    assert history[0]["learning_rate_at_end"] < 1e-2
    points = training.labelled(toy_points("99"))            # a scan it has not seen
    prob = training.predict(model, points)
    assert prob.dtype == torch.float64 and prob.shape == (len(points.target), 19)
    assert torch.allclose(prob.sum(dim=1), torch.ones(len(prob), dtype=torch.float64), atol=1e-6)
    assert (prob.argmax(dim=1) == points.target).float().mean() > 0.9
    assert not model.training and (points.target != 255).all()


def test_the_same_seed_gives_the_same_model_and_another_seed_another():
    first, _ = run_toy(seed=3, epochs=2)
    again, _ = run_toy(seed=3, epochs=2)
    other, _ = run_toy(seed=4, epochs=2)
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), again.parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(first.parameters(), other.parameters()))


def test_a_run_that_would_take_too_long_is_stopped_after_the_timing_steps():
    lines = []
    with pytest.raises(training.TooLong, match="above the limit"):
        run_toy(epochs=50, probe_steps=2, max_minutes=1e-9, log=lines.append)
    assert len(lines) == 1 and "timing after 2 steps" in lines[0] and "for all 150 steps" in lines[0]
    lines.clear()
    run_toy(epochs=1, probe_steps=2, max_minutes=60, log=lines.append)                # fast enough: it runs through
    assert sum("timing after" in line for line in lines) == 1 and sum("epoch 1/1" in line for line in lines) == 1


def test_read_ahead_keeps_the_order_and_never_reads_far_in_advance():
    started, finished = [], []

    def load(name):
        started.append(name)
        return name

    for item in data.read_ahead(list(range(50)), load, workers=4, ahead=5):
        finished.append(item)
        assert len(started) - len(finished) <= 5
    assert finished == list(range(50)) and sorted(started) == finished
    assert list(data.read_ahead([], load)) == []


# ---------------------------------------------------------------------------- the script

SOURCE = {"spunet": {"untrained": False, "checkpoint_sha256": "ab" * 32, "epoch": 50},
          "cenet": {"untrained": False, "checkpoint_sha256": "cd" * 32, "epoch": 160}}
T = {"spunet": 2.0, "cenet": 1.5}
ROAD, BUILDING, VEGETATION = 8, 12, 14


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["train_stacking.py", *map(str, argv)])
    return _common.run_masked(train_stacking.main)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three synthetic scans of router_train and of router_dev. spunet takes vegetation for building, cenet takes
    building for road, so neither expert is right everywhere but the pair always holds the answer.
    Returns (tmp, {role: frame names}, uploads, the common arguments)."""
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    names = {role: dumps.sample_frames(role, 3) for role in ("router_train", "router_dev")}
    by_sequence: dict[int, list[int]] = {}
    for name in itertools.chain(*names.values()):
        sequence, frame = splits.parse_frame_id(name)
        by_sequence.setdefault(sequence, []).append(frame)
    synthetic.write_tree(tmp_path / "data", by_sequence)
    rng = np.random.default_rng(0)
    says = {"spunet": {ROAD: ROAD, BUILDING: BUILDING, VEGETATION: BUILDING},
            "cenet": {ROAD: ROAD, BUILDING: ROAD, VEGETATION: VEGETATION}}
    for expert in dumps.EXPERTS:
        assert dumps.claim(tmp_path / "dumps", expert, SOURCE[expert]) is None
        for sequence, frames in by_sequence.items():
            for frame in frames:
                scan = dumps.scan_path(tmp_path / "data", sequence, frame)
                raw = np.fromfile(str(scan).replace("velodyne", "labels").replace(".bin", ".label"), dtype="<u4")
                target = metrics.train_ids(compact.map_labels(raw)).astype(np.int64)
                logits = rng.normal(0, 1, (len(target), C))
                for true_class, said in says[expert].items():
                    logits[target == true_class, said] += 6.0
                extras = {extra: rng.random(len(target)) < 0.25 for extra in dumps.EXTRAS[expert]}
                dumps.write_frame(tmp_path / "dumps", expert, sequence, frame,
                                  logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)), extras=extras)
    # the fitted files, as scripts/fit_temperatures.py and fit_feature_stats.py write them
    temperatures = tmp_path / "temperatures.json"
    temperatures.write_text(json.dumps({"sample_only": True, "experts": {
        e: {"temperature": T[e], "source": SOURCE[e]} for e in dumps.EXPERTS}}))
    inputs, log_q = features.Statistics(), features.Statistics(size=38)
    for name in names["router_train"]:
        frame = data.load_frame(tmp_path / "dumps", tmp_path / "data", *splits.parse_frame_id(name))
        tempered = features.tempered([torch.from_numpy(x) for x in frame.logps], [T["spunet"], T["cenet"]])
        inputs.add(features.compute(tempered, torch.from_numpy(frame.xyz), torch.from_numpy(frame.intensity),
                                    torch.from_numpy(frame.lost_pixel)))
        log_q.add(features.log_q_table(tempered))
    stats = tmp_path / "feature_stats.json"
    stats.write_text(json.dumps({"sample_only": True, "features": list(features.NAMES), **inputs.result(),
                                 "log_q": log_q.result(), "temperatures": T, "sources": SOURCE}))
    uploads = []
    monkeypatch.setattr(hf_store, "check", lambda kind, write=True: {"repo": "someone/fake", "private": True})
    monkeypatch.setattr(hf_store, "upload", lambda kind, sent: uploads.append((kind, sorted(sent))))
    monkeypatch.setattr(class_weights, "log_weights", lambda role: [1.0] * C)   # the real weights are 0 for no class here
    common = ("--dumps", tmp_path / "dumps", "--data-root", tmp_path / "data", "--temperatures", temperatures,
              "--feature-stats", stats, "--workers", 2, "--epochs", 30, "--frames-per-step", 2, "--learning-rate", 0.01)
    return tmp_path, names, uploads, common


@pytest.mark.parametrize("method", ["stacking", "stacking_residual"])
def test_a_run_on_samples_beats_both_experts_and_is_never_uploaded(world, monkeypatch, capsys, method):
    tmp, names, uploads, common = world
    assert run(monkeypatch, "--method", method, *common, "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    folder = tmp / "results" / "router" / "runs" / f"{method}-seed0"
    report = json.loads((folder / "report.json").read_text())
    assert report["sample_only"] is True and report["method"] == method and report["parameters"] == 25_619
    assert report["recipe"]["train_frames"] == 3 and report["recipe"]["temperatures"] == T
    assert len(report["history"]) == 30 and report["history"][-1]["loss"] < report["history"][0]["loss"]
    # each expert alone gets one of the three classes wrong everywhere; the stacked model reads both
    assert report["dev"]["miou"] > 0.9 and report["dev"]["accuracy"] > 0.9
    assert report["dev"]["frames"] == 3 and "ece" in report["dev"]
    confusions = np.load(folder / "dev_frame_confusions.npy")
    assert confusions.shape == (3, C, C) and confusions.sum() == report["dev"]["points"]
    saved = torch.load(folder / "model.pt", weights_only=False)
    assert saved["method"] == method and saved["recipe_sha256"] == report["recipe_sha256"]
    models.build(method).load_state_dict(saved["state_dict"])
    assert uploads == [] and "a run on samples is never uploaded" in out and "A SAMPLE of both splits" in out
    assert "timing after" in out and "epoch 30/30" in out and "mIoU over the 19 classes" in out


def test_a_real_run_is_uploaded_once_and_reported_when_repeated(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    real = {path: tmp / f"real_{path.name}" for path in (tmp / "temperatures.json", tmp / "feature_stats.json")}
    for source, target in real.items():                                   # the same files, not marked as samples
        target.write_text(json.dumps({**json.loads(source.read_text()), "sample_only": False}))
    common = tuple(real.get(value, value) for value in common)
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names[role]))  # pretend each split has these three frames
    repo = tmp / "repo"

    def upload(kind, sent):
        uploads.append((kind, sorted(sent)))
        for name, path in sent.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_bytes(path.read_bytes())

    def download(kind, name, local_dir):
        target = local_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / name).read_bytes())
        return target

    monkeypatch.setattr(hf_store, "upload", upload)
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*")
                                                                 if p.is_file()))
    assert run(monkeypatch, "--method", "stacking", *common) == 0
    out = capsys.readouterr().out
    wanted = [f"router/runs/stacking-seed0/{name}" for name in ("dev_frame_confusions.npy", "model.pt", "report.json")]
    assert uploads == [("checkpoints", wanted)] and "uploaded to the checkpoint repo under router/runs/stacking-seed0/" in out
    first = json.loads((repo / "router/runs/stacking-seed0/report.json").read_text())
    assert first["sample_only"] is False

    assert run(monkeypatch, "--method", "stacking", *common) == 0           # the notebook restarts: the cell runs again
    out = capsys.readouterr().out
    assert "is already in the checkpoint repo" in out and "nothing was trained" in out and len(uploads) == 1
    assert f"mIoU over the 19 classes:               {100 * first['dev']['miou']:6.1f}%" in out
    assert run(monkeypatch, "--method", "stacking", *common, "--learning-rate", 0.02) == 1   # the same name, another recipe
    assert "another recipe (different: ['learning_rate'])" in capsys.readouterr().out and len(uploads) == 1
    # files fitted on a sample are refused by a real run
    assert run(monkeypatch, "--method", "stacking_residual", *world[3]) == 1   # world[3]: the files marked as samples
    assert "was fitted on a sample of router_train" in capsys.readouterr().out and len(uploads) == 1


def test_missing_outputs_and_a_run_that_is_too_long_are_refused(world, monkeypatch, capsys):
    tmp, names, uploads, common = world
    assert run(monkeypatch, "--method", "stacking", *common, "--frames-per-role", 3, "--max-minutes", 1e-9) == 1
    out = capsys.readouterr().out
    assert "STOP: projected" in out and "Nothing was saved" in out
    assert not (tmp / "results" / "router" / "runs").exists()
    dumps.frame_path(tmp / "dumps", "spunet", *splits.parse_frame_id(names["router_dev"][0])).unlink()
    assert run(monkeypatch, "--method", "stacking", *common, "--frames-per-role", 3) == 1
    assert "1 of 3 frames of router_dev lack an expert output" in capsys.readouterr().out and uploads == []
