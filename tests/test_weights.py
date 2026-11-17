"""Baselines 4 and 5: router/weights.py (the fit by NLL), router/fusion.py (applying the weights) and
scripts/fit_weights.py (docs/PLAN.md §8). Made-up data only."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import fusion_world  # noqa: E402  (tests/fusion_world.py)
from router import files, fusion, weights  # noqa: E402
from scripts import _common, fit_weights  # noqa: E402

C = 5


def experts(rows: int, seed: int = 0) -> list[torch.Tensor]:
    """Two experts' log-probabilities for `rows` points: random distributions, one sharper than the other."""
    generator = torch.Generator().manual_seed(seed)
    return [torch.log_softmax(scale * torch.randn(rows, C, generator=generator, dtype=torch.float64), dim=1)
            for scale in (3.0, 1.5)]


def draw(prob: torch.Tensor, seed: int = 1) -> torch.Tensor:
    return torch.multinomial(prob, 1, generator=torch.Generator().manual_seed(seed)).squeeze(1)


def tempered_q(logps, temperatures):
    return torch.stack([torch.log_softmax(logp / t, dim=1) for logp, t in zip(logps, temperatures)], dim=1)


def test_both_start_as_the_mean_of_probabilities_and_match_the_numpy_rules():
    logps, temperatures = experts(50), [2.0, 0.5]
    log_q = tempered_q(logps, temperatures)
    mean = fusion.mean_of_probabilities([logp.numpy() for logp in logps], temperatures)
    for method in weights.METHODS:
        model = weights.build(method, 2, C)
        assert np.allclose(torch.exp(model.log_prob(log_q)).detach().numpy(), mean, atol=1e-12)
    torch.manual_seed(3)
    per_class, glob = weights.build("class_weights", 2, C), weights.build("global_weights", 2, C)
    with torch.no_grad():
        per_class.logits.normal_()
        glob.logits.normal_()
    a, w = per_class.weights().detach().numpy(), glob.weights().detach().numpy()
    assert a.shape == (2, C) and np.allclose(a.sum(axis=0), 1) and w.shape == (2,) and w.sum() == pytest.approx(1)
    stored = [logp.numpy() for logp in logps]
    assert np.allclose(torch.exp(per_class.log_prob(log_q)).detach().numpy(), fusion.class_weighted(stored, a, temperatures))
    assert np.allclose(torch.exp(glob.log_prob(log_q)).detach().numpy(), fusion.globally_weighted(stored, w, temperatures))
    assert np.allclose(fusion.class_weighted(stored, a, temperatures).sum(axis=1), 1)
    # the class-wise rule with the same weight for every class is the global rule
    same = np.repeat(w.reshape(2, 1), C, axis=1)
    assert np.allclose(fusion.class_weighted(stored, same, temperatures), fusion.globally_weighted(stored, w, temperatures))
    with pytest.raises(ValueError):
        fusion.globally_weighted(stored, [0.7, 0.7])
    with pytest.raises(ValueError):
        fusion.class_weighted(stored, np.ones((2, C + 1)) / 2)
    with pytest.raises(ValueError):
        weights.build("mlp")


def test_the_global_fit_finds_the_weights_the_labels_were_drawn_with():
    logps = experts(40_000)
    q = torch.exp(tempered_q(logps, [1.0, 1.0]))
    target = draw(0.8 * q[:, 0] + 0.2 * q[:, 1])
    result = weights.fit("global_weights", logps, target, [1.0, 1.0])
    assert result["weights"][0] == pytest.approx(0.8, abs=0.03) and sum(result["weights"]) == pytest.approx(1)
    assert result["nll_fitted"] < result["nll_start"] and result["points"] == 40_000 and result["evaluations"] > 1
    mean = -np.log(fusion.mean_of_probabilities([logp.numpy() for logp in logps])[np.arange(40_000), target.numpy()]).mean()
    assert result["nll_start"] == pytest.approx(mean)                     # the start is the mean of probabilities


def test_the_class_wise_fit_is_at_least_as_likely_as_the_weights_the_labels_were_drawn_with():
    logps = experts(40_000, seed=2)
    truth = torch.tensor([[0.9, 0.8, 0.5, 0.2, 0.1]], dtype=torch.float64)
    a = torch.cat([truth, 1 - truth])                                       # (2, C)
    q = torch.exp(tempered_q(logps, [1.5, 1.0]))
    mixed = (a.unsqueeze(0) * q).sum(dim=1)
    target = draw(mixed / mixed.sum(dim=1, keepdim=True), seed=3)
    result = weights.fit("class_weights", logps, target, [1.5, 1.0])
    model = weights.build("class_weights", 2, C)
    with torch.no_grad():
        model.logits.copy_(torch.log(a))
    at_truth = weights.mean_nll(model, logps, target, [1.5, 1.0])
    assert result["nll_fitted"] <= at_truth + 1e-6 < result["nll_start"]   # a maximum of the likelihood
    fitted = np.array(result["weights"])
    assert fitted.shape == (2, C) and np.allclose(fitted.sum(axis=0), 1)
    assert np.abs(fitted[0] - truth.numpy()[0]).max() < 0.1


def test_the_fit_is_deterministic_and_does_not_depend_on_the_pieces_or_the_float_type():
    logps = experts(3_000, seed=4)
    target = draw(torch.exp(logps[1]), seed=5)
    first = weights.fit("class_weights", logps, target, [2.0, 1.0])
    again = weights.fit("class_weights", logps, target, [2.0, 1.0])
    small = weights.fit("class_weights", logps, target, [2.0, 1.0], chunk=257)
    half = weights.fit("class_weights", [logp.half() for logp in logps], target, [2.0, 1.0])
    assert first["weights"] == again["weights"]
    assert np.allclose(first["weights"], small["weights"], atol=1e-6)
    assert np.allclose(first["weights"], half["weights"], atol=2e-3)       # float16 as stored is fine
    # the temperatures are applied inside: dividing beforehand at T = 1 gives the same fit
    scaled = weights.fit("class_weights", [logps[0] / 2.0, logps[1]], target, [1.0, 1.0])
    assert np.allclose(first["weights"], scaled["weights"], atol=1e-6)


def test_a_class_without_points_keeps_equal_weights_and_the_cap_is_reported():
    logps = experts(5_000, seed=6)
    target = draw(torch.exp(logps[0]), seed=7)
    target[target == 3] = 0                                     # class 3 has no point now
    result = weights.fit("class_weights", logps, target, [1.0, 1.0])
    fitted = np.array(result["weights"])
    assert result["fixed_classes"] == [3] and fitted[0, 3] == 0.5 and fitted[1, 3] == 0.5
    assert all(fitted[0, c] != 0.5 for c in (0, 1, 2, 4))
    assert result["reached_cap"] is False and result["iterations"] < weights.MAX_ITERATIONS
    assert result["largest_gradient"] < 1e-5                    # it settled
    short = weights.fit("class_weights", logps, target, [1.0, 1.0], max_iter=2)
    assert short["reached_cap"] is True and short["iterations"] <= 2
    assert weights.fit("global_weights", logps, target, [1.0, 1.0])["fixed_classes"] == []
    lines = []
    weights.fit("class_weights", logps, target, [1.0, 1.0], log=lines.append)
    assert lines and lines[0].startswith("    25 evaluations: NLL ")


def test_bad_input_is_refused():
    logps = experts(10)
    target = torch.zeros(10, dtype=torch.int64)
    for bad_target in (torch.full((10,), 255), torch.zeros(9, dtype=torch.int64), torch.zeros(10, dtype=torch.int32)):
        with pytest.raises(ValueError):
            weights.fit("global_weights", logps, bad_target, [1.0, 1.0])
    with pytest.raises(ValueError):
        weights.fit("global_weights", logps, target, [1.0, 0.0])
    with pytest.raises(ValueError):
        weights.fit("global_weights", [logps[0], logps[1][:9]], target, [1.0, 1.0])


# ---------------------------------------------------------------------------- scripts/fit_weights.py

def cenet_better_on_two_classes(expert, target, xyz, rng):
    """cenet is right on road (train id 8) and wrong elsewhere; spunet the other way round. The synthetic scans
    hold road, building (12) and vegetation (14) only."""
    logits = rng.normal(0, 1, (len(target), fusion_world.C))
    labelled = target != 255
    ours = (target == 8) if expert == "cenet" else (target != 8)
    said = np.where(ours, target, (target + 3) % fusion_world.C)
    logits[np.flatnonzero(labelled), said[labelled]] += 4.0
    return logits, ({"lost_pixel": np.zeros(len(target), dtype=bool)} if expert == "cenet" else {})


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["fit_weights.py", *map(str, argv)])
    return _common.run_masked(fit_weights.main)


@pytest.fixture
def world(tmp_path, monkeypatch):
    names, uploads, common = fusion_world.build(tmp_path, monkeypatch, cenet_better_on_two_classes)
    fitting = (common[0], common[1], common[2], common[3], common[4], common[5], "--workers", 2)   # dumps, data, temperatures
    return tmp_path, names, uploads, fitting, common


def test_a_fit_on_samples_is_written_and_never_uploaded(world, monkeypatch, capsys):
    tmp, names, uploads, fitting, _ = world
    assert run(monkeypatch, *fitting, "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    fitted = json.loads((tmp / "results" / "router" / "weights.json").read_text())
    assert fitted["sample_only"] is True and fitted["frames"] == 3 and fitted["temperatures"] == fusion_world.T
    assert fitted["sources"] == fusion_world.SOURCE
    per_class, glob = fitted["class_weights"], fitted["global_weights"]
    assert set(glob["weights"]) == {"spunet", "cenet"} and sum(glob["weights"].values()) == pytest.approx(1)
    assert all(len(values) == fusion_world.C for values in per_class["weights"].values())
    assert per_class["nll_fitted"] < glob["nll_fitted"] < glob["nll_start"] == pytest.approx(per_class["nll_start"])
    # cenet is the right expert for road, spunet for building and vegetation: the class-wise weights say so
    on_spunet = per_class["weights"]["spunet"]
    assert on_spunet[8] < 0.5 and on_spunet[12] > 0.5 and on_spunet[14] > 0.5
    # the 16 classes the synthetic scans do not contain keep the weights of the mean of probabilities
    assert per_class["fixed_classes"] == [c for c in range(fusion_world.C) if c not in (8, 12, 14)]
    assert all(on_spunet[c] == 0.5 for c in per_class["fixed_classes"])
    assert fitted["fit_settings"] == weights.FIT_SETTINGS and per_class["reached_cap"] in (True, False)
    assert "whose weights stay at 1/2: car, bicycle" in out and "LBFGS iterations of at most 300" in out
    stored, refusal = files.read_weights(tmp / "results" / "router" / "weights.json", fusion_world.SOURCE, fusion_world.T)
    assert refusal is None and stored == fitted
    assert uploads == [] and "a fit on a sample is never uploaded" in out and "weight on spunet per class" in out
    assert "baseline 5, global learned weights: spunet" in out and out.isascii()


def test_a_real_fit_is_uploaded_once_and_then_reused(world, monkeypatch, capsys):
    tmp, names, uploads, fitting, common = world
    real = fusion_world.make_real(tmp, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp, monkeypatch, uploads)
    real_fitting = (*real[:6], "--workers", 2)
    assert run(monkeypatch, *real_fitting) == 0
    assert uploads == [("checkpoints", ["router/weights.json"])] and "uploaded to the checkpoint repo" in capsys.readouterr().out
    first = json.loads((repo / "router" / "weights.json").read_text())
    assert first["sample_only"] is False and first["frames"] == 3
    assert run(monkeypatch, *real_fitting) == 0                             # the cell runs again
    out = capsys.readouterr().out
    assert "already holds the weights of baselines 4 and 5" in out and len(uploads) == 1
    # weights stored with other fit settings (as on 18 Nov, before the re-fit) are fitted again and replaced
    stored = json.loads((repo / "router" / "weights.json").read_text())
    del stored["fit_settings"]
    (repo / "router" / "weights.json").write_text(json.dumps(stored))
    assert run(monkeypatch, *real_fitting) == 0
    out = capsys.readouterr().out
    assert "cannot be used (fitted with other settings than those of router/weights.py)" in out and len(uploads) == 2
    assert run(monkeypatch, *real_fitting) == 0 and len(uploads) == 2       # and then reused
    capsys.readouterr()
    # other temperatures: the stored weights no longer fit, so the weights are fitted again
    other = tmp / "other_temperatures.json"
    content = json.loads(real[5].read_text())
    content["experts"]["cenet"]["temperature"] = 3.0
    other.write_text(json.dumps(content))
    assert run(monkeypatch, *real[:4], "--temperatures", other, "--workers", 2) == 0
    out = capsys.readouterr().out
    assert "cannot be used (" in out and "fitting again" in out and len(uploads) == 3
    assert json.loads((repo / "router" / "weights.json").read_text())["temperatures"]["cenet"] == 3.0


def test_weights_for_other_checkpoints_or_temperatures_are_refused(world):
    tmp, _, _, fitting, _ = world
    path = tmp / "weights.json"
    path.write_text(json.dumps({"sources": fusion_world.SOURCE, "temperatures": fusion_world.T,
                                "class_weights": {}, "global_weights": {}}))
    assert files.read_weights(path, fusion_world.SOURCE, fusion_world.T)[1] is None
    other = {**fusion_world.SOURCE, "cenet": {"checkpoint_sha256": "ef" * 32}}
    refusal = files.read_weights(path, other, fusion_world.T)[1]
    assert "the weights of cenet" in refusal and "fitted for checkpoint cdcdcdcdcdcd" in refusal and "efefefefefef" in refusal
    assert "fitted at the temperatures" in files.read_weights(path, fusion_world.SOURCE, {"spunet": 2.0, "cenet": 9.0})[1]
