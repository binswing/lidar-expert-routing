"""The router's inputs: router/features.py, router/data.py, router/files.py, scripts/fit_feature_stats.py (PLAN §7)."""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import synthetic_scans as synthetic  # noqa: E402  (tests/synthetic_scans.py)
from protocol import dumps, splits  # noqa: E402
from router import data, features, files  # noqa: E402
from scripts import _common, fit_feature_stats, hf_store  # noqa: E402

NAMES = ["spunet_max_prob", "spunet_entropy", "spunet_margin", "cenet_max_prob", "cenet_entropy", "cenet_margin",
         "disagreement", "js_divergence", "range_m", "elevation_rad", "intensity", "log_density", "lost_pixel"]


def column(table: torch.Tensor, name: str) -> torch.Tensor:
    return table[:, NAMES.index(name)]


def test_the_thirteen_inputs_and_their_order():
    assert list(features.NAMES) == NAMES and features.VOXEL_M == 0.5


def test_the_inputs_of_a_hand_computed_point():
    p, q = [0.7, 0.2, 0.1], [0.1, 0.6, 0.3]
    log_q = [torch.log(torch.tensor([p, p])), torch.log(torch.tensor([q, p]))]     # point 0: p against q; point 1: p twice
    xyz = torch.tensor([[3.0, 4.0, 12.0], [3.2, 4.1, 12.3]])                       # both in the same 0.5 m voxel
    out = features.compute(log_q, xyz, torch.tensor([0.25, 0.5]), torch.tensor([True, False]))
    assert out.shape == (2, 13) and out.dtype == torch.float32

    def entropy(d):
        return -sum(x * math.log(x) for x in d)

    mixture = [(a + b) / 2 for a, b in zip(p, q)]
    expected = [0.7, entropy(p), 0.5, 0.6, entropy(q), 0.3, 1.0, entropy(mixture) - (entropy(p) + entropy(q)) / 2,
                13.0, math.atan2(12.0, 5.0), 0.25, math.log(1 + 2), 1.0]
    assert out[0].tolist() == pytest.approx(expected, abs=1e-6)
    assert column(out, "disagreement")[1] == 0 and column(out, "js_divergence")[1] == pytest.approx(0.0, abs=1e-7)
    assert column(out, "lost_pixel")[1] == 0 and column(out, "intensity")[1] == 0.5


def test_the_limits_of_entropy_margin_and_divergence():
    uniform = torch.full((1, 19), math.log(1 / 19))
    sure_a = torch.log(torch.tensor([[1.0] + [0.0] * 18]))                         # -inf where the probability is 0
    sure_b = torch.log(torch.tensor([[0.0, 1.0] + [0.0] * 17]))
    geometry = (torch.zeros(1, 3), torch.zeros(1), torch.zeros(1, dtype=torch.bool))
    out = features.compute([uniform, sure_a], *geometry)
    assert column(out, "spunet_entropy").item() == pytest.approx(math.log(19), abs=1e-5)
    assert column(out, "spunet_margin").item() == pytest.approx(0.0, abs=1e-7)
    assert column(out, "cenet_entropy").item() == 0.0 and column(out, "cenet_margin").item() == 1.0
    assert column(out, "range_m").item() == 0.0 and column(out, "elevation_rad").item() == 0.0   # a point at the sensor
    apart = features.compute([sure_a, sure_b], *geometry)
    assert column(apart, "js_divergence").item() == pytest.approx(math.log(2), abs=1e-6)         # nothing in common
    assert column(apart, "disagreement").item() == 1.0
    assert torch.isfinite(out).all() and torch.isfinite(apart).all()


def test_density_counts_the_points_of_the_same_voxel():
    xyz = torch.tensor([[0.1, 0.1, 0.1], [0.4, 0.4, 0.4], [0.49, 0.0, 0.0],      # three in the voxel [0, 0.5)^3
                        [0.5, 0.1, 0.1],                                           # the next voxel along x
                        [-0.1, 0.1, 0.1], [-0.4, 0.3, 0.2],                        # two on the other side of x = 0
                        [60.3, -41.2, 1.9]])
    assert features.log_density(xyz).tolist() == pytest.approx([math.log(4)] * 3 + [math.log(2)] + [math.log(3)] * 2
                                                               + [math.log(2)], abs=1e-6)
    with pytest.raises(ValueError, match="too far"):
        features.log_density(torch.tensor([[1e7, 0.0, 0.0]]))


def reference(logps, temperatures, xyz, intensity, lost_pixel) -> np.ndarray:
    """The same inputs written out point by point with numpy, in float64."""
    rows = []
    qs = []
    for logp, t in zip(logps, temperatures):
        scaled = logp.astype(np.float64) / t
        q = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        qs.append(q / q.sum(axis=1, keepdims=True))
    voxels = {}
    for point in xyz.astype(np.float64):
        voxels[tuple(np.floor(point / 0.5).astype(int))] = voxels.get(tuple(np.floor(point / 0.5).astype(int)), 0) + 1
    for i in range(len(xyz)):
        row = []
        for q in qs:
            ordered = np.sort(q[i])[::-1]
            row += [ordered[0], -sum(v * math.log(v) for v in q[i] if v > 0), ordered[0] - ordered[1]]
        m = (qs[0][i] + qs[1][i]) / 2
        kl = sum(0.5 * a * math.log(a / c) for q in qs for a, c in zip(q[i], m) if a > 0)
        x, y, z = xyz[i].astype(np.float64)
        row += [float(qs[0][i].argmax() != qs[1][i].argmax()), kl, math.sqrt(x * x + y * y + z * z),
                math.atan2(z, math.hypot(x, y)), float(intensity[i]),
                math.log(1 + voxels[tuple(np.floor(xyz[i].astype(np.float64) / 0.5).astype(int))]), float(lost_pixel[i])]
        rows.append(row)
    return np.array(rows)


def random_inputs(seed: int, n: int = 600):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 4, (2, n, 19))
    logps = [dumps.to_fp16(z - np.log(np.exp(z).sum(axis=1, keepdims=True))) for z in logits]       # as stored
    xyz = (rng.normal(0, 1, (n, 3)) * [1.5, 1.5, 0.3]).astype(np.float32)                              # dense: voxels are shared
    return logps, xyz, rng.random(n).astype(np.float32), rng.random(n) < 0.3


def torch_inputs(logps, temperatures, xyz, intensity, lost_pixel):
    log_q = features.tempered([torch.from_numpy(x) for x in logps], temperatures)
    return features.compute(log_q, torch.from_numpy(xyz), torch.from_numpy(intensity), torch.from_numpy(lost_pixel))


@pytest.mark.parametrize("temperatures", [[1.0, 1.0], [2.2083, 1.9372]])
def test_the_inputs_agree_with_a_point_by_point_reference(temperatures):
    logps, xyz, intensity, lost_pixel = random_inputs(0)
    out = torch_inputs(logps, temperatures, xyz, intensity, lost_pixel)
    expected = reference(logps, temperatures, xyz, intensity, lost_pixel)
    assert np.abs(out.numpy() - expected).max() < 2e-5
    assert (column(out, "log_density") > math.log(2) + 0.1).float().mean() > 0.3   # the test really shares voxels


def test_tempered_is_the_distribution_at_the_temperature():
    logps, *_ = random_inputs(1, n=50)
    stored = [torch.from_numpy(x) for x in logps]
    for log_q, logp, t in zip(features.tempered(stored, [2.0, 0.5]), stored, [2.0, 0.5]):
        assert log_q.dtype == torch.float32 and torch.allclose(torch.exp(log_q).sum(dim=1), torch.ones(50), atol=1e-5)
        assert torch.allclose(log_q, torch.log_softmax(logp.double() / t, dim=1).float(), atol=1e-5)
        assert torch.equal(log_q.argmax(dim=1), logp.double().argmax(dim=1))
    for bad in ([1.0], [1.0, 0.0], [1.0, -2.0]):
        with pytest.raises(ValueError, match="positive temperature"):
            features.tempered(stored, bad)


def test_inputs_that_do_not_describe_the_same_points_are_refused():
    logps, xyz, intensity, lost_pixel = random_inputs(2, n=20)
    log_q = features.tempered([torch.from_numpy(x) for x in logps], [1.0, 1.0])
    tensors = (torch.from_numpy(xyz), torch.from_numpy(intensity), torch.from_numpy(lost_pixel))
    with pytest.raises(ValueError, match="two experts"):
        features.compute(log_q[:1], *tensors)
    with pytest.raises(ValueError, match="same points"):
        features.compute([log_q[0], log_q[1][:-1]], *tensors)
    with pytest.raises(ValueError, match="same points"):
        features.compute(log_q, tensors[0], tensors[1][:-1], tensors[2])


def test_statistics_and_standardising():
    tables = [torch_inputs(*random_inputs(seed, n)[:1], [1.0, 1.0], *random_inputs(seed, n)[1:]) for seed, n in ((3, 400), (4, 150))]
    statistics = features.Statistics()
    for table in tables:
        statistics.add(table)
    result = statistics.result()
    everything = torch.cat(tables).double().numpy()
    assert result["points"] == 550
    assert result["mean"] == pytest.approx(everything.mean(axis=0).tolist(), abs=1e-9)
    assert result["std"] == pytest.approx(everything.std(axis=0).tolist(), abs=1e-9)        # divided by N, not N - 1
    assert result["min"] == everything.min(axis=0).tolist() and result["max"] == everything.max(axis=0).tolist()

    standard = features.standardise(torch.cat(tables), result["mean"], result["std"])
    assert standard.dtype == torch.float32
    assert standard.mean(dim=0).abs().max() < 1e-4 and (standard.std(dim=0, unbiased=False) - 1).abs().max() < 1e-4
    constant = features.standardise(torch.ones(5, 13), [1.0] * 13, [0.0] * 13)                # an input that never varies
    assert torch.equal(constant, torch.zeros(5, 13))
    with pytest.raises(ValueError, match="NaN or infinite"):
        statistics.add(torch.full((2, 13), float("nan")))
    with pytest.raises(ValueError, match="expected"):
        statistics.add(torch.zeros(2, 12))
    with pytest.raises(ValueError, match="no point"):
        features.Statistics().result()


# ---------------------------------------------------------------------------- frames on disk, and the script

SOURCE = {"spunet": {"untrained": False, "checkpoint_sha256": "ab" * 32, "epoch": 50},
          "cenet": {"untrained": False, "checkpoint_sha256": "cd" * 32, "epoch": 160}}
T = {"spunet": 2.0, "cenet": 1.5}


def temperatures_file(path, sample_only: bool = False, **shas):
    experts = {name: {"temperature": T[name], "source": {**SOURCE[name], **({"checkpoint_sha256": shas[name]} if name in shas else {})}}
               for name in T}
    path.write_text(json.dumps({"role": "router_train", "sample_only": sample_only, "experts": experts}))
    return path


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Three synthetic router_train scans with made-up outputs of both experts. Returns (tmp, frame names, uploads)."""
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    names = dumps.sample_frames("router_train", 3)
    by_sequence: dict[int, list[int]] = {}
    for name in names:
        sequence, frame = splits.parse_frame_id(name)
        by_sequence.setdefault(sequence, []).append(frame)
    counts = synthetic.write_tree(tmp_path / "data", by_sequence)
    rng = np.random.default_rng(5)
    for expert in dumps.EXPERTS:
        assert dumps.claim(tmp_path / "dumps", expert, SOURCE[expert]) is None
        for (sequence, frame), n in counts.items():
            logits = rng.normal(0, 4, (n, 19))
            extras = {extra: rng.random(n) < 0.25 for extra in dumps.EXTRAS[expert]}
            dumps.write_frame(tmp_path / "dumps", expert, sequence, frame,
                              logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)), extras=extras)
    uploads = []
    monkeypatch.setattr(hf_store, "check", lambda kind, write=True: {"repo": "someone/fake", "private": True})
    monkeypatch.setattr(hf_store, "listing", lambda kind: [])                # an empty checkpoint repo
    monkeypatch.setattr(hf_store, "upload", lambda kind, sent: uploads.append((kind, {k: v.read_text() for k, v in sent.items()})))
    return tmp_path, names, uploads


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["fit_feature_stats.py", *map(str, argv)])
    return _common.run_masked(fit_feature_stats.main)


def args(tmp):
    return ("--dumps", tmp / "dumps", "--data-root", tmp / "data", "--workers", 2)


def test_a_frame_is_read_with_one_row_per_point(world):
    tmp, names, _ = world
    sequence, frame_number = splits.parse_frame_id(names[0])
    frame = data.load_frame(tmp / "dumps", tmp / "data", sequence, frame_number)
    points = np.fromfile(dumps.scan_path(tmp / "data", sequence, frame_number), dtype="<f4").reshape(-1, 4)
    assert frame.name == names[0] and np.array_equal(frame.xyz, points[:, :3]) and np.array_equal(frame.intensity, points[:, 3])
    assert len(frame.logps) == 2 and all(logp.dtype == np.float16 and logp.shape == (len(points), 19) for logp in frame.logps)
    assert frame.lost_pixel.dtype == bool and frame.target.shape == (len(points),)
    assert set(np.unique(frame.target)) <= {8, 12, 14, 255}                # road, building, vegetation, unlabeled

    path = dumps.frame_path(tmp / "dumps", "cenet", sequence, frame_number, extra="lost_pixel")
    np.save(path, np.load(path)[:-1])
    with pytest.raises(dumps.DumpError, match=names[0]):
        data.load_frame(tmp / "dumps", tmp / "data", sequence, frame_number)
    with pytest.raises(splits.ProtocolError):                              # expert_train never reaches the router side
        data.load_frame(tmp / "dumps", tmp / "data", 7, 0)


def expected_statistics(tmp, names) -> dict:
    tables = []
    for name in names:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        tables.append(torch_inputs(frame.logps, [T["spunet"], T["cenet"]], frame.xyz, frame.intensity, frame.lost_pixel))
    everything = torch.cat(tables).double().numpy()
    return {"points": len(everything), "mean": everything.mean(axis=0), "std": everything.std(axis=0)}


def test_statistics_of_a_sample_are_marked_and_never_uploaded(world, monkeypatch, capsys):
    tmp, names, uploads = world
    temperatures = temperatures_file(tmp / "t.json", sample_only=True)
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures, "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    report = json.loads((tmp / "results" / "router" / "feature_stats_sample.json").read_text())
    expected = expected_statistics(tmp, names)
    assert report["sample_only"] is True and report["frames"] == 3 and report["points"] == expected["points"]
    assert report["features"] == NAMES and report["temperatures"] == T and report["sources"] == SOURCE
    assert report["mean"] == pytest.approx(expected["mean"].tolist(), abs=1e-6)
    assert report["std"] == pytest.approx(expected["std"].tolist(), abs=1e-6)
    assert all(low <= mean <= high for low, mean, high in zip(report["min"], report["mean"], report["max"]))
    assert uploads == [] and "statistics of a sample are never uploaded" in out and "A SAMPLE of the split" in out
    assert len(report["log_q"]["mean"]) == len(report["log_q"]["std"]) == 38 and report["log_q"]["points"] == report["points"]
    assert all(value < 0 for value in report["log_q"]["mean"]) and "ln q of spunet, over its 19 classes" in out
    assert all(name in out for name in NAMES) and out.isascii()
    # the file is what the models will read, and it is tied to checkpoints and temperatures
    path = tmp / "results" / "router" / "feature_stats_sample.json"
    stats, refusal = files.read_feature_stats(path, SOURCE, T, features.NAMES)
    assert refusal is None and stats["mean"] == report["mean"]
    assert "the ones in use are" in files.read_feature_stats(path, SOURCE, {**T, "cenet": 1.6}, features.NAMES)[1]
    other = {**SOURCE, "spunet": {**SOURCE["spunet"], "checkpoint_sha256": "ef" * 32}}
    assert "fitted for checkpoint abababababab" in files.read_feature_stats(path, other, T, features.NAMES)[1]
    assert "the code computes" in files.read_feature_stats(path, SOURCE, T, features.NAMES[:-1])[1]


def test_statistics_of_the_whole_role_are_uploaded(world, monkeypatch, capsys):
    tmp, names, uploads = world
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))       # pretend router_train has these three frames
    (tmp / "results" / "router").mkdir(parents=True)
    temperatures_file(tmp / "results" / "router" / "temperatures.json")    # where scripts/fit_temperatures.py leaves it
    assert run(monkeypatch, *args(tmp)) == 0
    out = capsys.readouterr().out
    path = tmp / "results" / "router" / "feature_stats.json"
    assert json.loads(path.read_text())["sample_only"] is False
    assert uploads == [("checkpoints", {"router/feature_stats.json": path.read_text()})]
    assert "uploaded to the checkpoint repo as router/feature_stats.json" in out


def test_the_temperatures_come_from_the_repo_when_they_are_not_on_the_disk(world, monkeypatch, capsys):
    tmp, names, uploads = world
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))
    fetched = []

    def download(kind, path_in_repo, local_dir):
        fetched.append((kind, path_in_repo))
        target = local_dir / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        return temperatures_file(target)

    monkeypatch.setattr(hf_store, "download", download)
    assert run(monkeypatch, *args(tmp), "--no-upload") == 0
    assert fetched == [("checkpoints", "router/temperatures.json")] and uploads == []
    assert "temperatures fetched from the checkpoint repo" in capsys.readouterr().out


def test_what_does_not_belong_together_is_refused(world, monkeypatch, capsys):
    tmp, names, uploads = world
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures_file(tmp / "a.json", cenet="ef" * 32),
               "--frames-per-role", 3) == 1
    assert "the temperature of cenet" in capsys.readouterr().out
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures_file(tmp / "b.json", sample_only=True)) == 1
    assert "temperatures from a sample fit" in capsys.readouterr().out
    dumps.frame_path(tmp / "dumps", "cenet", *splits.parse_frame_id(names[2]), extra="lost_pixel").unlink()
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures_file(tmp / "c.json")) == 1
    assert "1 of 3 frames of router_train lack an expert output" in capsys.readouterr().out
    assert uploads == [] and not (tmp / "results" / "router").exists()


def test_statistics_in_the_repo_are_reused_and_old_ones_replaced(world, monkeypatch, capsys):
    tmp, names, uploads = world
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))
    temperatures = temperatures_file(tmp / "t.json")
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures) == 0
    stored = uploads[0][1]["router/feature_stats.json"]
    in_repo = {"router/feature_stats.json": stored}
    capsys.readouterr()

    def download(kind, name, local_dir):
        target = local_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(in_repo[name])
        return target

    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(in_repo))
    monkeypatch.setattr(hf_store, "download", download)
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures) == 0
    assert "already holds these statistics" in capsys.readouterr().out and len(uploads) == 1
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures, "--force") == 0
    assert len(uploads) == 2 and "already holds" not in capsys.readouterr().out

    # a file from before the log-probabilities were added (as uploaded on 17 Nov) is computed anew
    old = json.loads(stored)
    del old["log_q"]
    in_repo["router/feature_stats.json"] = json.dumps(old)
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures) == 0
    out = capsys.readouterr().out
    assert "cannot be used" in out and "run scripts/fit_feature_stats.py again" in out and len(uploads) == 3
    assert "log_q" in json.loads(uploads[2][1]["router/feature_stats.json"])


# ---------------------------------------------------------------------------- the RQ2 ablations (PLAN §10)

def test_the_groups_of_inputs_an_ablation_leaves_out():
    from router import runs
    assert set(features.INPUT_GROUPS) == set(runs.WITHOUT) == {"geometry", "uncertainty"}
    assert features.INPUT_GROUPS["geometry"] == ("range_m", "elevation_rad", "intensity", "log_density")
    assert features.INPUT_GROUPS["uncertainty"] == tuple(NAMES[:8])
    # the two groups do not overlap, and only lost_pixel is in neither
    assert set(NAMES) - set(features.INPUT_GROUPS["geometry"]) - set(features.INPUT_GROUPS["uncertainty"]) == {"lost_pixel"}
    assert features.columns_without("geometry") == [0, 1, 2, 3, 4, 5, 6, 7, 12]
    assert features.columns_without("uncertainty") == [8, 9, 10, 11, 12]
    with pytest.raises(ValueError, match="unknown group of inputs"):
        features.columns_without("lost_pixel")


def unit_statistics(tmp, names) -> dict:
    tables = []
    for name in names:
        frame = data.load_frame(tmp / "dumps", tmp / "data", *splits.parse_frame_id(name))
        tables.append(torch_inputs(frame.logps, [1.0, 1.0], frame.xyz, frame.intensity, frame.lost_pixel))
    everything = torch.cat(tables).double().numpy()
    return {"points": len(everything), "mean": everything.mean(axis=0), "std": everything.std(axis=0)}


def test_statistics_at_t_1_read_no_temperatures_and_are_stored_under_their_own_name(world, monkeypatch, capsys):
    tmp, names, uploads = world
    # a sample: no temperature file exists anywhere, and none is needed
    assert run(monkeypatch, *args(tmp), "--unit-temperatures", "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    path = tmp / "results" / "router" / "feature_stats_t1_sample.json"
    report = json.loads(path.read_text())
    expected = unit_statistics(tmp, names)
    assert report["temperatures"] == {"spunet": 1.0, "cenet": 1.0} and report["unit_temperatures"] is True
    assert report["sample_only"] is True and report["points"] == expected["points"]
    assert report["mean"] == pytest.approx(expected["mean"].tolist(), abs=1e-6)
    assert report["std"] == pytest.approx(expected["std"].tolist(), abs=1e-6)
    assert report["mean"] != pytest.approx(expected_statistics(tmp, names)["mean"].tolist(), abs=1e-3)   # not those at T_k
    assert "(T = 1 for both: the RQ2 ablation)" in out and uploads == []
    assert not (tmp / "results" / "router" / "feature_stats_sample.json").exists()
    stats, refusal = files.read_feature_stats(path, SOURCE, {"spunet": 1.0, "cenet": 1.0}, features.NAMES)
    assert refusal is None and stats["mean"] == report["mean"]
    assert "the ones in use are" in files.read_feature_stats(path, SOURCE, T, features.NAMES)[1]   # never taken for T_k

    # the whole role: uploaded as router/feature_stats_t1.json, and reused once it is in the repo
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))
    assert run(monkeypatch, *args(tmp), "--unit-temperatures") == 0
    assert "uploaded to the checkpoint repo as router/feature_stats_t1.json" in capsys.readouterr().out
    assert list(uploads[0][1]) == [files.FEATURE_STATS_UNIT] == ["router/feature_stats_t1.json"]
    in_repo = dict(uploads[0][1])

    def download(kind, name, local_dir):
        target = local_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(in_repo[name])
        return target

    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(in_repo))
    monkeypatch.setattr(hf_store, "download", download)
    assert run(monkeypatch, *args(tmp), "--unit-temperatures") == 0
    assert "already holds these statistics" in capsys.readouterr().out and len(uploads) == 1
    # the statistics at T_k are a file of their own: one at T = 1 in the repo is not taken for them
    assert run(monkeypatch, *args(tmp), "--temperatures", temperatures_file(tmp / "t.json")) == 0
    assert "already holds" not in capsys.readouterr().out and list(uploads[1][1]) == ["router/feature_stats.json"]

    assert run(monkeypatch, *args(tmp), "--unit-temperatures", "--temperatures", tmp / "t.json") == 1
    assert "STOP: --temperatures has no use with --unit-temperatures" in capsys.readouterr().out and len(uploads) == 2
