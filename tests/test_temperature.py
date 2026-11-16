"""Per-expert temperatures: router/temperature.py and scripts/fit_temperatures.py (docs/PLAN.md §7)."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import synthetic_scans as synthetic  # noqa: E402  (tests/synthetic_scans.py)
from eval import metrics  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from router import files, temperature  # noqa: E402
from scripts import _common, fit_temperatures, hf_store  # noqa: E402

C = 19


def expert_with_known_temperature(scale: float, points: int = 200_000, seed: int = 0):
    """Labels drawn from softmax(z); the "stored" output is log_softmax(scale * z).

    softmax((scale * z) / T) equals the distribution the labels came from exactly when T = scale.
    """
    generator = torch.Generator().manual_seed(seed)
    z = 2.0 * torch.randn(points, C, generator=generator, dtype=torch.float64)
    target = torch.multinomial(torch.softmax(z, dim=1), 1, generator=generator).squeeze(1)
    return torch.log_softmax(scale * z, dim=1), target, torch.log_softmax(z, dim=1)


@pytest.mark.parametrize("scale", [1.8, 1.0, 0.6])       # too sure, well calibrated, too cautious
def test_the_fit_finds_the_temperature_the_labels_were_drawn_with(scale):
    logp, target, true_logp = expert_with_known_temperature(scale)
    result = temperature.fit(logp, target)
    assert result["temperature"] == pytest.approx(scale, rel=0.02)
    assert result["points"] == 200_000 and result["evaluations"] >= 1
    assert result["nll_after"] <= result["nll_before"] + 1e-12
    assert result["nll_after"] == pytest.approx(temperature.mean_nll(true_logp, target, 1.0), abs=2e-4)
    if scale != 1.0:
        assert result["nll_after"] < result["nll_before"] - 0.01


def test_the_fit_is_at_the_minimum_and_does_not_depend_on_the_chunk_size():
    logp, target, _ = expert_with_known_temperature(1.5, points=30_000, seed=1)
    result = temperature.fit(logp, target)
    best = result["temperature"]
    for other in (0.97 * best, 1.03 * best):
        assert temperature.mean_nll(logp, target, other) > result["nll_after"]
    small = temperature.fit(logp, target, chunk=777)
    assert small["temperature"] == pytest.approx(best, rel=1e-9)
    assert small["nll_after"] == pytest.approx(result["nll_after"], rel=1e-12)
    stored = temperature.fit(logp.to(torch.float16), target)               # the outputs are stored as float16
    assert stored["temperature"] == pytest.approx(best, rel=5e-3)


def test_the_nll_is_the_one_of_the_metrics_code():
    logp, target, _ = expert_with_known_temperature(1.3, points=5_000, seed=2)
    prob = torch.softmax(logp, dim=1).numpy()
    sums = metrics.calibration_sums(prob, target.numpy(), 15, 1e-12)
    assert temperature.mean_nll(logp, target, 1.0) == pytest.approx(metrics.nll(sums), rel=1e-12)
    flat = torch.softmax(logp / 2.0, dim=1).numpy()
    assert temperature.mean_nll(logp, target, 2.0) == pytest.approx(
        metrics.nll(metrics.calibration_sums(flat, target.numpy(), 15, 1e-12)), rel=1e-12)


def test_unlabelled_points_and_wrong_shapes_are_refused():
    logp, target, _ = expert_with_known_temperature(1.0, points=100)
    unlabelled = target.clone()
    unlabelled[3] = 255
    for bad_logp, bad_target in ((logp, unlabelled), (logp, target[:-1]), (logp, target.to(torch.int32)),
                                 (logp[:, 0], target), (logp[:0], target[:0])):
        with pytest.raises(ValueError):
            temperature.fit(bad_logp, bad_target)
        with pytest.raises(ValueError):
            temperature.mean_nll(bad_logp, bad_target, 1.0)


# ---------------------------------------------------------------------------- the script

SOURCE = {"spunet": {"untrained": False, "checkpoint_sha256": "ab" * 32, "epoch": 50},
          "cenet": {"untrained": False, "checkpoint_sha256": "cd" * 32, "epoch": 160}}


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["fit_temperatures.py", *map(str, argv)])
    return _common.run_masked(fit_temperatures.main)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three synthetic router_train scans. spunet is wrong on 30% of the points and always 99.9% sure;
    cenet is wrong on 10% and never more than 50% sure. Returns (tmp, the three frame names, uploads)."""
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    names = dumps.sample_frames("router_train", 3)
    by_sequence: dict[int, list[int]] = {}
    for name in names:
        sequence, frame = splits.parse_frame_id(name)
        by_sequence.setdefault(sequence, []).append(frame)
    synthetic.write_tree(tmp_path / "data", by_sequence)
    rng = np.random.default_rng(0)
    for expert, (confidence, wrong_share) in {"spunet": (0.999, 0.3), "cenet": (0.5, 0.1)}.items():
        assert dumps.claim(tmp_path / "dumps", expert, SOURCE[expert]) is None
        for name in names:
            sequence, frame = splits.parse_frame_id(name)
            scan = dumps.scan_path(tmp_path / "data", sequence, frame)
            raw = np.fromfile(str(scan).replace("velodyne", "labels").replace(".bin", ".label"), dtype="<u4")
            target = metrics.train_ids(compact.map_labels(raw)).astype(np.int64)
            says = np.where(target == 255, 0, target)
            wrong = rng.random(len(target)) < wrong_share
            says = np.where(wrong, (says + 1) % C, says)
            prob = np.full((len(target), C), (1 - confidence) / (C - 1))
            prob[np.arange(len(target)), says] = confidence
            dumps.write_frame(tmp_path / "dumps", expert, sequence, frame, np.log(prob))
    uploads = []
    monkeypatch.setattr(hf_store, "check", lambda kind, write=True: {"repo": "someone/fake", "private": True})
    monkeypatch.setattr(hf_store, "listing", lambda kind: [])                # an empty checkpoint repo
    monkeypatch.setattr(hf_store, "upload", lambda kind, files: uploads.append((kind, {k: v.read_text() for k, v in files.items()})))
    return tmp_path, names, uploads


def args(tmp):
    return ("--dumps", tmp / "dumps", "--data-root", tmp / "data", "--workers", 2)


def test_a_sample_fit_is_marked_and_never_uploaded(world, monkeypatch, capsys):
    tmp, _, uploads = world
    assert run(monkeypatch, *args(tmp), "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    report = json.loads((tmp / "results" / "router" / "temperatures_sample.json").read_text())
    assert report["role"] == "router_train" and report["frames"] == 3 and report["sample_only"] is True
    spunet, cenet = report["experts"]["spunet"], report["experts"]["cenet"]
    assert spunet["temperature"] > 1.5 and cenet["temperature"] < 0.8      # too sure; too cautious
    for expert in (spunet, cenet):
        assert expert["nll_after"] < expert["nll_before"] and expert["points"] == spunet["points"] > 0
    assert spunet["source"] == SOURCE["spunet"] and cenet["source"] == SOURCE["cenet"]
    assert uploads == [] and "a sample fit is never uploaded" in out and "A SAMPLE of the split" in out
    assert "the expert was too sure" in out and "the expert was too cautious" in out
    assert not (tmp / "results" / "router" / "temperatures.json").exists()
    # the file is what scripts/eval_fusion.py --temperatures reads
    temperatures, refusal = files.read_temperatures(tmp / "results" / "router" / "temperatures_sample.json", SOURCE)
    assert refusal is None and temperatures == {"spunet": spunet["temperature"], "cenet": cenet["temperature"]}


def test_the_fit_on_the_whole_role_is_uploaded(world, monkeypatch, capsys):
    tmp, names, uploads = world
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))       # pretend router_train has these three frames
    assert run(monkeypatch, *args(tmp)) == 0
    out = capsys.readouterr().out
    path = tmp / "results" / "router" / "temperatures.json"
    report = json.loads(path.read_text())
    assert report["sample_only"] is False and report["frames"] == 3
    assert uploads == [("checkpoints", {"router/temperatures.json": path.read_text()})]
    assert "uploaded to the checkpoint repo as router/temperatures.json" in out
    uploads.clear()
    assert run(monkeypatch, *args(tmp), "--no-upload") == 0
    assert uploads == [] and "not uploaded" in capsys.readouterr().out


def test_missing_or_untrained_outputs_are_refused(world, monkeypatch, capsys):
    tmp, names, uploads = world
    dumps.frame_path(tmp / "dumps", "cenet", *splits.parse_frame_id(names[1])).unlink()
    assert run(monkeypatch, *args(tmp), "--frames-per-role", 3) == 1
    assert "1 of 3 frames of router_train have no cenet output" in capsys.readouterr().out
    assert run(monkeypatch, *args(tmp)) == 1                               # the whole role: nearly everything is missing
    assert "frames of router_train have no spunet output" in capsys.readouterr().out
    (tmp / "dumps" / "spunet" / "source.json").write_text(json.dumps({"untrained": True, "checkpoint_sha256": None}))
    assert run(monkeypatch, *args(tmp), "--frames-per-role", 3) == 1
    assert "untrained weights" in capsys.readouterr().out
    assert uploads == [] and not (tmp / "results" / "router").exists()


def test_temperatures_in_the_repo_are_reused_not_fitted_again(world, monkeypatch, capsys):
    """A notebook that restarts runs the cell again; the two numbers everything depends on must stay as they are."""
    tmp, names, uploads = world
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))
    assert run(monkeypatch, *args(tmp)) == 0
    stored = uploads[0][1]["router/temperatures.json"]
    capsys.readouterr()

    def download(kind, name, local_dir):
        target = local_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(stored)
        return target

    monkeypatch.setattr(hf_store, "listing", lambda kind: ["router/temperatures.json"])
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(fit_temperatures.temperature, "fit", lambda *a, **k: pytest.fail("fitted again"))
    (tmp / "results" / "router" / "temperatures.json").unlink()                # a new session: an empty disk
    assert run(monkeypatch, *args(tmp)) == 0
    out = capsys.readouterr().out
    assert "already holds the temperatures of these checkpoints; nothing was fitted" in out and len(uploads) == 1
    assert (tmp / "results" / "router" / "temperatures.json").read_text() == stored
