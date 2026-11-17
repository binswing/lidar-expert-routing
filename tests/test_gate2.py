"""scripts/gate2.py: the three choices of Gate 2, both rules, the block bootstrap and gap closed, from a made-up
checkpoint repo. Every method's per-frame confusion matrices are made from the same scans: a method with error
level e gets wrong exactly the points whose code is below e, so a higher level is wrong on a superset of the
points and has the lower mIoU. Nothing is trained."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from eval import metrics
from router import runs
from scripts import _common, gate2, hf_store

FRAMES, POINTS, CLASSES = 210, 40, 19
RNG = np.random.default_rng(11)
TARGET = RNG.integers(0, 18, (FRAMES, POINTS))          # never class 18, as a split may lack a class
CODE = RNG.permutation(FRAMES * POINTS).reshape(FRAMES, POINTS) % 100   # which points a method gets wrong

GRID = {(0.1, 0.25): 16, (0.1, 1.0): 15, (0.5, 0.25): 14, (0.5, 1.0): 13, (1.0, 0.25): 12, (1.0, 1.0): 10}
SEED_STEP = (0, 0, 1)                                    # seed 2 is one level worse: a range above 0
LEARNED = {"stacking": 30, "stacking_residual": 32, "amvnet": 20}
AS_STORED = {"spunet": 25, "cenet": 35, "mean_prob": 13, "mean_logprob": 15, "oracle": 2, "either_right": 1}
WITH_T = {"spunet": 25, "cenet": 35, "mean_prob": 14, "mean_logprob": 16, "class_weights": 22, "global_weights": 18,
          "oracle": 3, "either_right": 1}


def confusions(level: int) -> np.ndarray:
    pred = np.where(CODE < level, (TARGET + 1) % CLASSES, TARGET)
    return np.stack([metrics.confusion_matrix(t, p, CLASSES) for t, p in zip(TARGET, pred)]).astype(np.int32)


def miou_of(level: int) -> float:
    return metrics.miou(confusions(level).sum(axis=0))


def run_report(name: str, method: str, seed: int, miou: float) -> dict:
    return {"run": name, "method": method, "seed": seed, "sample_only": False, "dev_frames": FRAMES,
            "recipe_sha256": f"sha of {name}", "train_seconds": 600.0, "history": [],
            "dev": {"points": FRAMES * POINTS, "miou": miou, "miou_seen_classes": miou, "accuracy": 0.9,
                    "iou": {"car": miou}, "range_bins": [{"from_m": 0, "to_m": None, "points": FRAMES * POINTS, "miou": miou}],
                    "far": {"from_m": 30, "points": 10, "miou": miou}, "ece": 0.01, "nll": 0.4, "brier": 0.17}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A folder standing in for the checkpoint repo, filled with every file Gate 2 reads; results/ in tmp_path."""
    repo = tmp_path / "repo"
    state = SimpleNamespace(repo=repo, uploads=[], results=tmp_path / "results")

    def write(name: str, content) -> None:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, np.ndarray):
            np.save(path, content)
        else:
            path.write_text(json.dumps(content), encoding="utf-8")

    def put_run(name: str, method: str, seed: int, level: int) -> None:
        write(runs.report_path(name), run_report(name, method, seed, miou_of(level)))
        write(f"{runs.FOLDER}/{name}/{gate2.RUN_CONFUSIONS}", confusions(level))

    def put_fusion(variant: str, levels: dict, groups=None) -> None:
        write(runs.fusion_report_path(variant), {"role": "router_dev", "sample_only": False, "frames": FRAMES,
                                                 "recipe_sha256": f"sha of {variant}",
                                                 "methods": {m: {"miou": miou_of(level)} for m, level in levels.items()}})
        path = repo / f"{runs.FUSION_FOLDER}/router_dev-{variant}/{gate2.FUSION_CONFUSIONS}"
        np.savez_compressed(path, groups=np.full(FRAMES, 6) if groups is None else groups,
                            **{m: confusions(level) for m, level in levels.items()})

    def per_seed(level) -> tuple:
        """A level for each seed: given as three, or one level with SEED_STEP added."""
        return level if isinstance(level, tuple) else tuple(level + step for step in SEED_STEP)

    def fill(grid=GRID, learned=LEARNED) -> None:
        for (lambda_route, tau), level in grid.items():
            for seed, at in zip(runs.SEEDS, per_seed(level)):
                put_run(runs.run_name(lambda_route, tau, seed), "router", seed, at)
        for method, level in learned.items():
            for seed, at in zip(runs.SEEDS, per_seed(level)):
                put_run(f"{method}-seed{seed}", method, seed, at)
        put_fusion("as-stored", AS_STORED)
        put_fusion("temperatures", WITH_T)

    def download(kind: str, name: str, local_dir: Path) -> Path:
        assert kind == "checkpoints"
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / name).read_bytes())
        return target

    def upload(kind: str, files: dict) -> None:
        assert kind == "checkpoints"
        state.uploads.append(sorted(files))
        for name, local in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_bytes(Path(local).read_bytes())

    def results_dir(name: str) -> Path:
        path = state.results / name
        path.mkdir(parents=True, exist_ok=True)
        return path

    monkeypatch.setattr(hf_store, "check", lambda kind, write=True: {"repo": "someone/fake", "private": True})
    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*")
                                                                 if p.is_file()))
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(hf_store, "upload", upload)
    monkeypatch.setattr(gate2, "results_dir", results_dir)
    monkeypatch.setattr(gate2, "dev_frames", lambda: tuple(f"06/{i:06d}" for i in range(FRAMES)))
    state.write, state.put_run, state.put_fusion, state.fill = write, put_run, put_fusion, fill
    return state


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["gate2.py", *argv])
    return _common.run_masked(gate2.main)


def stored(world) -> dict:
    return json.loads((world.repo / gate2.STORED).read_text(encoding="utf-8"))


def mean_of(level: int) -> float:
    return float(np.mean([miou_of(level + step) for step in SEED_STEP]))


def test_gate2_makes_the_three_choices_by_their_rules_and_applies_both_rules(world, monkeypatch, capsys):
    world.fill()
    assert run(monkeypatch) == 0
    out = capsys.readouterr().out
    result = stored(world)
    assert world.uploads == [[gate2.STORED]]
    assert json.loads((world.results / "router" / "gate2.json").read_text(encoding="utf-8"))["choices"] == result["choices"]

    choices = result["choices"]
    assert (choices["router"]["lambda_route"], choices["router"]["tau"]) == (1.0, 1.0)          # the highest mean of the 6
    assert choices["router"]["runs"] == [runs.run_name(1.0, 1.0, s) for s in runs.SEEDS]
    assert choices["stacking"]["method"] == "stacking" and choices["stacking"]["baseline"] == "baseline 6"
    assert choices["best_baseline"]["label"] == "baseline 2, mean of probabilities, T = 1"     # level 13, the best of 1 to 7
    assert choices["best_baseline"]["source"] == {"variant": "as-stored", "method": "mean_prob"}
    assert set(result["candidates"]) == set(runs.EXPECTED)

    router = mean_of(10)
    assert result["primary_rule"]["difference"] == pytest.approx(router - mean_of(30), abs=1e-12)
    assert result["primary_rule"]["holds"] is True
    assert result["second_comparison"]["difference"] == pytest.approx(router - miou_of(13), abs=1e-12)
    router_range = miou_of(10) - miou_of(11)
    assert result["second_comparison"]["largest_range"] == pytest.approx(router_range, abs=1e-12)
    assert result["second_comparison"]["holds"] is (router - miou_of(13) > router_range)
    assert "primary rule, router - stacking: " in out and "Gate 2: the primary rule HOLDS on router_dev" in out

    # every configuration against both, for the record: the one at level 13 does not beat the best baseline at 13
    record = {(row["lambda_route"], row["tau"]): row for row in result["configurations"]}
    assert record[(0.5, 1.0)]["against_best_baseline"]["holds"] is False
    assert record[(1.0, 1.0)]["against_best_baseline"] == result["second_comparison"]
    assert all(row["against_stacking"]["holds"] for row in result["configurations"])


def test_the_bootstrap_uses_the_checked_matrices_of_the_chosen_methods(world, monkeypatch, capsys):
    world.fill()
    assert run(monkeypatch) == 0
    result = stored(world)
    settings = metrics.load_config()["bootstrap"]
    groups = np.full(FRAMES, 6)
    router = np.stack([confusions(10 + step) for step in SEED_STEP])
    expected = {"router_minus_stacking": np.stack([confusions(30 + step) for step in SEED_STEP]),
                "router_minus_best_baseline": confusions(13)}
    for key, other in expected.items():
        again = metrics.block_bootstrap_difference(router, other, groups, block_frames=settings["block_frames"],
                                                   resamples=settings["resamples"], seed=gate2.BOOTSTRAP_SEED)
        assert result["bootstrap"][key] == json.loads(json.dumps(again))
    assert result["bootstrap"]["router_minus_stacking"]["seeds"] == [3, 3]
    assert result["bootstrap"]["router_minus_best_baseline"]["seeds"] == [3, 1]                # a baseline without seeds
    assert result["bootstrap"]["router_minus_stacking"]["frames_per_block"] == [10, 50]        # 4 blocks of 50, one of 10
    low, high = result["bootstrap"]["router_minus_best_baseline"]["ci95"]
    assert low <= result["second_comparison"]["difference"] <= high
    assert result["checked"] == ["spunet (as-stored)", *[runs.run_name(1.0, 1.0, s) for s in runs.SEEDS],
                                 *[f"stacking-seed{s}" for s in runs.SEEDS], "mean_prob (as-stored)"]


def test_gap_closed_uses_the_best_single_expert_and_the_oracle_of_the_stored_outputs(world, monkeypatch, capsys):
    world.fill()
    assert run(monkeypatch) == 0
    gap = stored(world)["gap_closed"]
    single, oracle = miou_of(25), miou_of(2)                                          # spunet; the oracle at T = 1, not T_k
    assert (gap["best_single"], gap["best_single_miou"], gap["oracle_miou"]) == ("spunet", single, oracle)
    assert gap["methods"]["router, lambda_route 1, tau 1"] == pytest.approx((mean_of(10) - single) / (oracle - single))
    assert gap["methods"]["baseline 1, spunet alone"] == 0.0
    assert gap["methods"]["baseline 4, class-wise weights, T_k"] == pytest.approx((miou_of(22) - single) / (oracle - single))
    assert gap["methods"]["amvnet (baseline 7)"] == pytest.approx((mean_of(20) - single) / (oracle - single))


def test_a_learned_best_baseline_is_compared_with_all_its_seeds(world, monkeypatch, capsys):
    world.fill(learned={"stacking": 30, "stacking_residual": 28, "amvnet": 9})       # 6b beats 6; 7 beats every method
    assert run(monkeypatch) == 0
    out = capsys.readouterr().out
    result = stored(world)
    assert result["choices"]["stacking"]["method"] == "stacking_residual"
    assert result["choices"]["best_baseline"] == {"label": "amvnet (baseline 7)", "source": {"learned": "amvnet"},
                                                  "miou": result["candidates"]["amvnet (baseline 7)"]}
    assert result["second_comparison"]["holds"] is False and result["primary_rule"]["holds"] is True
    assert "second comparison, router - best baseline: " in out and "does NOT hold" in out
    assert result["bootstrap"]["router_minus_best_baseline"]["seeds"] == [3, 3]
    assert result["bootstrap"]["router_minus_best_baseline"]["difference"] == pytest.approx(mean_of(10) - mean_of(9), abs=1e-12)
    assert [f"amvnet-seed{s}" for s in runs.SEEDS] == result["checked"][-3:]


def test_a_best_baseline_with_temperatures_is_read_from_that_stored_result(world, monkeypatch, capsys):
    world.fill()
    world.put_fusion("temperatures", {**WITH_T, "mean_prob": 12})                     # now better than at T = 1 (13)
    assert run(monkeypatch) == 0
    result = stored(world)
    assert result["choices"]["best_baseline"]["label"] == "baseline 2, mean of probabilities, T_k"
    assert result["choices"]["best_baseline"]["source"] == {"variant": "temperatures", "method": "mean_prob"}
    assert result["checked"][-1] == "mean_prob (temperatures)"
    assert result["bootstrap"]["router_minus_best_baseline"]["difference"] == pytest.approx(mean_of(10) - miou_of(12), abs=1e-12)


def test_when_the_primary_rule_fails_the_report_becomes_a_negative_result(world, monkeypatch, capsys):
    world.fill(learned={"stacking": 10, "stacking_residual": 32, "amvnet": 20})      # stacking as good as the router
    assert run(monkeypatch) == 0
    out = capsys.readouterr().out
    assert stored(world)["primary_rule"]["holds"] is False
    assert "Gate 2: the primary rule does NOT hold on router_dev" in out and "honest negative result" in out

    # the verdict follows the primary rule alone: here the second comparison holds and the primary rule does not,
    # because one stacking seed is far better than the others (a range larger than the router's lead)
    (world.repo / gate2.STORED).unlink()
    world.fill(grid={**GRID, (1.0, 1.0): (10, 10, 10)}, learned={"stacking": (9, 30, 30), "stacking_residual": 32, "amvnet": 20})
    assert run(monkeypatch) == 0
    out = capsys.readouterr().out
    result = stored(world)
    assert result["primary_rule"]["holds"] is False and result["second_comparison"]["holds"] is True
    assert "Gate 2: the primary rule does NOT hold on router_dev" in out


def test_anything_missing_or_a_sample_is_refused_and_nothing_is_stored(world, monkeypatch, capsys):
    world.fill()
    (world.repo / runs.report_path("amvnet-seed2")).unlink()
    assert run(monkeypatch) == 1
    assert "STOP: 1 reports are not in the checkpoint repo: router/runs/amvnet-seed2/report.json" in capsys.readouterr().out
    assert world.uploads == [] and not (world.results / "router" / "gate2.json").exists()

    world.fill()
    world.write(runs.report_path("router-lambda0.1-tau0.25-seed1"),
                {**run_report("router-lambda0.1-tau0.25-seed1", "router", 1, miou_of(16)), "sample_only": True})
    assert run(monkeypatch) == 1
    assert "STOP: router-lambda0.1-tau0.25-seed1: not a run scored on all 210 scans" in capsys.readouterr().out

    for change in ({"frames": FRAMES - 10}, {"sample_only": True}, {"role": "router_train"}):
        world.fill()
        path = world.repo / runs.fusion_report_path("temperatures")
        world.write(runs.fusion_report_path("temperatures"), {**json.loads(path.read_text(encoding="utf-8")), **change})
        assert run(monkeypatch) == 1
        assert "STOP: the stored fusion result temperatures: not a result on all 210 scans" in capsys.readouterr().out

    world.fill()
    world.put_fusion("temperatures", {k: v for k, v in WITH_T.items() if k != "global_weights"})
    assert run(monkeypatch) == 1
    assert "STOP: the candidates of the second comparison are not those of PLAN section 6: missing " \
           "['baseline 5, global weights, T_k']" in capsys.readouterr().out
    assert world.uploads == []


def test_per_frame_matrices_that_do_not_fit_are_refused(world, monkeypatch, capsys):
    world.fill()
    name = runs.run_name(1.0, 1.0, 1)
    world.write(f"{runs.FOLDER}/{name}/{gate2.RUN_CONFUSIONS}", confusions(10)[::-1].copy())     # the scans in another order
    assert run(monkeypatch) == 1
    assert f"STOP: {name}: the true-class counts per scan differ from those of spunet (as-stored)" in capsys.readouterr().out

    world.fill()
    world.write(f"{runs.FOLDER}/{name}/{gate2.RUN_CONFUSIONS}", confusions(11))                 # another run's matrices
    assert run(monkeypatch) == 1
    assert f"STOP: {name}: the per-frame matrices give mIoU" in capsys.readouterr().out

    world.fill()
    world.write(f"{runs.FOLDER}/{name}/{gate2.RUN_CONFUSIONS}", confusions(10)[:-1].copy())     # one scan short
    assert run(monkeypatch) == 1
    assert f"STOP: {name}: per-frame matrices of shape (209, 19, 19)" in capsys.readouterr().out

    world.fill()
    world.put_fusion("as-stored", AS_STORED, groups=np.full(FRAMES, 8))                         # the scans of another sequence
    assert run(monkeypatch) == 1
    assert "STOP: the stored fusion result as-stored: its scans are not those of router_dev" in capsys.readouterr().out
    assert world.uploads == []


def test_gate2_is_fixed_once(world, monkeypatch, capsys):
    world.fill()
    assert run(monkeypatch) == 0
    first = stored(world)
    capsys.readouterr()
    assert run(monkeypatch) == 0                                                     # the same stored files: reported
    assert "already holds this Gate 2 result" in capsys.readouterr().out and len(world.uploads) == 1

    world.put_run(runs.run_name(0.1, 0.25, 0), "router", 0, 17)                       # a stored run changed since
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert "STOP: the checkpoint repo holds another Gate 2 result" in out and "'candidates'" not in out
    assert stored(world) == first and len(world.uploads) == 1
    assert run(monkeypatch, "--force") == 0
    assert "it is replaced (--force)" in capsys.readouterr().out and len(world.uploads) == 2
    assert stored(world)["configurations"][0]["miou"]["values"]["0"] == miou_of(17)


def test_no_store_only_prints_and_writes_the_local_file(world, monkeypatch, capsys):
    world.fill()
    assert run(monkeypatch, "--no-store") == 0
    assert "not stored (--no-store)" in capsys.readouterr().out
    assert world.uploads == [] and (world.results / "router" / "gate2.json").exists()
