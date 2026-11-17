"""router/runs.py and scripts/router_grid.py: the runs of the router grid, what their seeds say together,
and the job that trains the missing ones. The reports here are made up; no model is trained (that is
tests/test_router.py, which also runs this job on real reports)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from router import runs
from scripts import _common, hf_store, router_grid

EXPERTS = ["spunet", "cenet"]
STACKING = {"stacking": (0.549, 0.552, 0.551), "stacking_residual": (0.549, 0.548, 0.549)}   # the dev mIoU of 17 Nov


def made_up_miou(lambda_route: float, tau: float, seed: int) -> float:
    """Higher with lambda_route and with tau = 1, and 0.1 point per seed: the best configuration is (1, 1)."""
    return 0.60 + 0.02 * lambda_route + (0.01 if tau == 1.0 else 0.0) + 0.001 * seed


def report(miou: float, seed: int = 0, method: str = "router", lean: float = 0.6) -> dict:
    """A run's report with the fields scripts/_fusion_run.py writes, filled with made-up numbers."""
    def both(first: float) -> dict:
        return {"spunet": first, "cenet": 1 - first}

    parts = {"cross_entropy": 0.47, "lovasz": 0.43} | ({"route": 0.046, "balance": 0.001 * seed} if method == "router" else {})
    history = [{"epoch": 1, "loss": 0.93, **parts}, {"epoch": 2, "loss": 0.92, **parts, "cross_entropy": 0.46},
               {"epoch": 3, "loss": 0.91 + 0.003 * seed, **parts} | ({"route": 0.044, "balance": 0.0} if method == "router" else {})]
    out = {"run": "made up", "method": method, "seed": seed, "train_seconds": 630.0, "history": history, "dev": {
        "points": 1000, "miou": miou, "miou_seen_classes": miou - 0.01, "accuracy": 0.89,
        "iou": {"car": miou + 0.2, "bicycle": miou - 0.2, "motorcyclist": None},
        "range_bins": [{"from_m": 0, "to_m": 10, "points": 600, "miou": miou + 0.05},
                       {"from_m": 10, "to_m": None, "points": 400, "miou": miou - 0.05}],
        "far": {"from_m": 30, "points": 100, "miou": miou - 0.2}, "ece": 0.02, "nll": 0.4, "brier": 0.17}}
    if method == "router":
        out["routing"] = {
            "experts": EXPERTS, "points": 1000, "mean_weight": both(0.5),
            "range_bins": [{"from_m": 0, "to_m": 10, "points": 600, "mean_weight": both(0.49)},
                           {"from_m": 10, "to_m": None, "points": 400, "mean_weight": both(0.515)}],
            "outcomes": {name: {"points": points, "share_of_points": points / 1000, "mean_weight": both(first),
                                "larger_weight_on": both(larger), "fused_right": right}
                         for name, points, first, larger, right in (
                             ("both_right", 800, 0.5, 0.4, 1.0), ("only_spunet_right", 50, lean, 0.75, 0.7),
                             ("only_cenet_right", 50, 1 - lean, 0.25, 0.6), ("neither_right", 100, 0.5, 0.5, 0.0))}}
    return out


# ------------------------------------------------------------------ router/runs.py

def test_the_grid_is_the_18_runs_of_the_plan_under_the_names_the_training_script_gives():
    grid = runs.grid()
    assert len(grid) == 18 and len({run["name"] for run in grid}) == 18
    assert [run["seed"] for run in grid] == [0] * 6 + [1] * 6 + [2] * 6        # every configuration with seed 0 first
    assert [(run["lambda_route"], run["tau"]) for run in grid[:6]] == [
        (0.1, 0.25), (0.1, 1.0), (0.5, 0.25), (0.5, 1.0), (1.0, 0.25), (1.0, 1.0)]
    assert grid[3]["name"] == "router-lambda0.5-tau1-seed0"                     # the run of 17 Nov is stored under this name
    assert grid[6]["name"] == "router-lambda0.1-tau0.25-seed1" and grid[-1]["name"] == "router-lambda1-tau1-seed2"
    assert [run["name"] for run in runs.grid((2,))] == [run["name"] for run in grid[12:]]
    # settings that are not the plan's defaults show in the name, so such a run is never taken for a run of the grid
    assert runs.run_name(0.1, 0.25, 2, lambda_balance=0) == "router-lambda0.1-tau0.25-balance0-seed2"
    assert runs.run_name(0.5, 1, 0, balance_floor=0.25) == "router-lambda0.5-tau1-floor0.25-seed0"
    assert runs.report_path("some-run") == "router/runs/some-run/report.json"


def test_mean_and_range_over_the_seeds():
    summary = runs.over_seeds({1: report(0.63, seed=1, lean=0.7), 0: report(0.60, lean=0.6), 2: report(0.61, seed=2, lean=0.65)})
    miou = summary["miou"]
    assert miou["values"] == {0: 0.60, 1: 0.63, 2: 0.61} and list(miou["values"]) == [0, 1, 2]
    assert miou["mean"] == pytest.approx(1.84 / 3) and miou["range"] == pytest.approx(0.03)
    assert summary["far"]["mean"] == pytest.approx(1.84 / 3 - 0.2) and summary["bin/1"]["range"] == pytest.approx(0.03)
    assert summary["iou/car"]["mean"] == pytest.approx(1.84 / 3 + 0.2)
    assert summary["iou/motorcyclist"] == {"values": {0: None, 1: None, 2: None}, "mean": None, "range": None}   # n/a stays n/a
    assert summary["train_minutes"]["mean"] == pytest.approx(10.5) and summary["nll"]["range"] == 0
    assert summary["weight/spunet"]["mean"] == pytest.approx(0.5) and summary["weight_bin/1/cenet"]["mean"] == pytest.approx(0.485)
    assert summary["only_spunet_right/weight/spunet"]["mean"] == pytest.approx(0.65)
    assert summary["only_cenet_right/weight/cenet"]["mean"] == pytest.approx(0.65)
    assert summary["only_cenet_right/larger/cenet"]["mean"] == pytest.approx(0.75)
    assert summary["only_spunet_right/share"]["mean"] == pytest.approx(0.05)
    assert summary["neither_right/fused_right"]["mean"] == 0
    assert summary["first/loss"]["mean"] == pytest.approx(0.93) and summary["last/loss"]["mean"] == pytest.approx(0.913)
    assert summary["first/route"]["mean"] == pytest.approx(0.046) and summary["last/route"]["mean"] == pytest.approx(0.044)
    assert summary["last/balance"]["mean"] == 0 and summary["balance_max"]["values"] == {0: 0.0, 1: 0.001, 2: 0.002}

    one = runs.over_seeds({0: report(0.6, method="stacking")})                  # one seed: range 0; a baseline has no weights
    assert one["miou"] == {"values": {0: 0.6}, "mean": 0.6, "range": 0} and "weight/spunet" not in one
    assert one["last/loss"]["mean"] == 0.91 and "last/route" not in one and "balance_max" not in one
    assert runs.over_seeds({}) == {}


def test_the_decision_rule_needs_a_difference_larger_than_both_ranges():
    def entry(mean, spread):
        return {"mean": mean, "range": spread}

    wide = runs.decision(entry(0.64, 0.002), entry(0.55, 0.003))
    assert wide["difference"] == pytest.approx(0.09) and wide["largest_range"] == 0.003 and wide["holds"] is True
    assert runs.decision(entry(0.637, 0.004), entry(0.636, 0.0))["holds"] is False    # +0.1 point, the router's range is 0.4
    assert runs.decision(entry(0.637, 0.0), entry(0.636, 0.004))["holds"] is False    # the baseline's range counts as well
    assert runs.decision(entry(0.75, 0.25), entry(0.5, 0.0))["holds"] is False        # equal to the range is not larger
    assert runs.decision(entry(0.5, 0.0), entry(0.6, 0.0))["holds"] is False          # the router is below
    assert runs.decision(entry(0.637, 0.0), entry(0.636, 0.0))["holds"] is True       # a baseline without seeds has range 0


def test_the_best_configuration_is_one_that_has_every_seed():
    full = runs.over_seeds({seed: report(0.61, seed=seed) for seed in runs.SEEDS})
    better = runs.over_seeds({seed: report(0.62, seed=seed) for seed in runs.SEEDS})
    partial = runs.over_seeds({0: report(0.70), 1: report(0.70, seed=1)})
    assert runs.best({"a": full, "b": better, "c": partial}) == "b"
    assert runs.best({"c": partial}) is None and runs.best({}) is None
    assert runs.best({"c": partial}, seeds=(0, 1)) == "c"


# ------------------------------------------------------------------ scripts/router_grid.py

@pytest.fixture
def world(tmp_path, monkeypatch):
    """A folder that stands in for the checkpoint repo, and a stand-in for the training process: it is
    recorded and writes a made-up report into the repo, unless the run is listed in `fail` (exit code 1,
    nothing stored) or in `silent` (exit code 0, nothing stored). A run in `late` is stored and then ends
    with exit code 1."""
    repo = tmp_path / "repo"
    state = SimpleNamespace(repo=repo, launched=[], fail=set(), silent=set(), late=set(), checks=[])

    def put(name: str, content: dict) -> None:
        path = repo / runs.report_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")

    def download(kind: str, name: str, local_dir: Path) -> Path:
        assert kind == "checkpoints"
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / name).read_bytes())
        return target

    def launch(command: list[str]) -> int:
        state.launched.append(command)
        assert command[:2] == [sys.executable, str(router_grid.TRAIN)] and len(command) == 8
        given = dict(zip(command[2::2], command[3::2]))
        lambda_route, tau, seed = float(given["--lambda-route"]), float(given["--tau"]), int(given["--seed"])
        name = runs.run_name(lambda_route, tau, seed)
        if name in state.fail:
            return 1
        if name not in state.silent:
            put(name, report(made_up_miou(lambda_route, tau, seed), seed=seed))
        return 1 if name in state.late else 0

    def check(kind: str, write: bool = True) -> dict:
        state.checks.append((kind, write))
        return {"repo": "someone/fake", "private": True}

    monkeypatch.setattr(hf_store, "check", check)
    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*")
                                                                 if p.is_file()))
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(router_grid, "launch", launch)
    state.put = put
    return state


def put_stacking(world, values: dict = STACKING) -> None:
    for method, per_seed in values.items():
        for seed, miou in enumerate(per_seed):
            world.put(f"{method}-seed{seed}", report(miou, seed=seed, method=method))


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["router_grid.py", *map(str, argv)])
    return _common.run_masked(router_grid.main)


def test_the_job_trains_the_missing_runs_in_order_and_shows_all_of_them(world, monkeypatch, capsys):
    world.put("router-lambda0.5-tau1-seed0", report(made_up_miou(0.5, 1.0, 0)))      # the run of 17 Nov
    put_stacking(world)
    assert run(monkeypatch) == 0
    out = capsys.readouterr().out
    assert "the router grid (PLAN section 7): 18 runs, 1 in the checkpoint repo, 17 not yet" in out
    wanted = [run for run in runs.grid() if run["name"] != "router-lambda0.5-tau1-seed0"]
    assert world.launched == [[sys.executable, str(router_grid.TRAIN), "--lambda-route", f"{run['lambda_route']:g}",
                               "--tau", f"{run['tau']:g}", "--seed", str(run["seed"])] for run in wanted]
    assert world.launched[0][2:] == ["--lambda-route", "0.1", "--tau", "0.25", "--seed", "0"]
    assert world.launched[-1][2:] == ["--lambda-route", "1", "--tau", "1", "--seed", "2"]
    assert world.checks == [("checkpoints", True)]
    assert "=== grid: run 1 of 17, router-lambda0.1-tau0.25-seed0, started " in out
    assert "=== grid: router-lambda0.1-tau0.25-seed0 stored after 0.0 min, mIoU 60.20%; 16 runs left, about 0.0 h ===" in out
    assert "=== grid: router-lambda1-tau1-seed2 stored after 0.0 min, mIoU 63.20%; that was the last one ===" in out
    assert "FAILED" not in out and "STOP" not in out

    assert "=== the router grid on router_dev: 18 of 18 runs are in the checkpoint repo ===" in out
    lines = out.splitlines()
    head = next(line for line in lines if "seed 0" in line and "range" in line)
    assert head.split() == ["|", "seed", "0", "seed", "1", "seed", "2", "|", "mean", "range", "|", "mIoU-17", "30", "m+", "acc",
                            "ECE", "NLL", "min"]
    best = next(line for line in lines if line.startswith("  router, lambda_route 1, tau 1 "))
    assert best.split("|")[1:] == ["   63.00   63.10   63.20 ", "   63.10    0.20 ", "   62.10   43.10   89.00    2.00  0.4000    10.5"]
    plain = next(line for line in lines if line.startswith("  stacking (baseline 6) "))
    assert plain.split("|")[1:3] == ["   54.90   55.20   55.10 ", "   55.07    0.30 "]
    residual = next(line for line in lines if line.startswith("  stacking_residual (baseline 6b) "))
    assert residual.split("|")[1:3] == ["   54.90   54.80   54.90 ", "   54.87    0.10 "]
    assert len(best.split("|")[0]) == len(plain.split("|")[0]) == len(head.split("|")[0])       # the columns line up

    columns = next(line for line in lines if line.split() == ["0.1/0.25", "0.1/1", "0.5/0.25", "0.5/1", "1/0.25", "1/1"])
    assert columns
    assert next(line for line in lines if line.startswith("  0-10 m ")).split()[-6:] == ["65.3", "66.3", "66.1", "67.1", "67.1", "68.1"]
    assert next(line for line in lines if line.startswith("  10+ m ")).split()[-1] == "58.1"
    assert next(line for line in lines if line.startswith("  30 m and more ")).split()[-1] == "43.1"
    assert next(line for line in lines if line.startswith("  car ")).split()[-1] == "83.1"
    assert next(line for line in lines if line.startswith("  motorcyclist ")).split()[-6:] == ["n/a"] * 6
    assert next(line for line in lines if line.startswith("  mean weight on spunet, all points ")).split()[-6:] == ["0.500"] * 6
    assert next(line for line in lines if line.startswith("  mean weight on spunet, 10+ m ")).split()[-1] == "0.515"
    assert next(line for line in lines if line.startswith("  only spunet right: mean weight on spunet ")).split()[-1] == "0.600"
    assert next(line for line in lines if line.startswith("  only cenet right: mean weight on cenet ")).split()[-1] == "0.600"
    assert next(line for line in lines if line.startswith("  only cenet right: larger weight on cenet, % ")).split()[-1] == "75.0"
    assert next(line for line in lines if line.startswith("  only spunet right: % of the points ")).split()[-1] == "5.0"
    assert next(line for line in lines if line.startswith("  both right: fused prediction right, % ")).split()[-1] == "100.0"
    assert next(line for line in lines if line.startswith("  L (all terms, weighted), first epoch ")).split()[-6:] == ["0.9300"] * 6
    assert next(line for line in lines if line.startswith("  L (all terms, weighted), last epoch ")).split()[-6:] == ["0.9130"] * 6
    assert next(line for line in lines if line.startswith("  L_route, first epoch ")).split()[-1] == "0.0460"
    assert next(line for line in lines if line.startswith("  L_route, last epoch ")).split()[-1] == "0.0440"
    assert next(line for line in lines if line.startswith("  L_bal, last epoch ")).split()[-1] == "0.0000"
    assert next(line for line in lines if line.startswith("  L_bal, largest of any epoch and any seed ")).split()[-6:] == ["0.0020"] * 6

    assert "highest mean mIoU: lambda_route 1, tau 1: mean 63.10%, range 0.20 over 3 seeds" in out
    assert "stacking with the higher mean: stacking (baseline 6), mean 55.07%, range 0.30" in out
    assert ("mean(router) - mean(stacking) = +8.03 points; the larger of the two ranges = 0.30 points; "
            "the difference is larger than that range") in out
    assert all(ord(character) < 128 for character in out)                           # the job log is plain ASCII

    assert run(monkeypatch) == 0                                                    # started again: nothing is left to train
    out = capsys.readouterr().out
    assert len(world.launched) == 17 and "18 runs, 18 in the checkpoint repo, 0 not yet" in out
    assert "18 of 18 runs are in the checkpoint repo" in out and "=== grid: run" not in out


def test_a_small_lead_over_stacking_is_reported_as_not_larger_than_the_range(world, monkeypatch, capsys):
    for run_ in runs.grid():
        world.put(run_["name"], report(made_up_miou(run_["lambda_route"], run_["tau"], run_["seed"]), seed=run_["seed"]))
    put_stacking(world, {"stacking": (0.629, 0.630, 0.631), "stacking_residual": (0.60, 0.60, 0.60)})
    assert run(monkeypatch, "--table") == 0
    out = capsys.readouterr().out
    assert "stacking with the higher mean: stacking (baseline 6), mean 63.00%, range 0.20" in out
    assert ("mean(router) - mean(stacking) = +0.10 points; the larger of the two ranges = 0.20 points; "
            "the difference is NOT larger than that range") in out
    assert ("the second comparison of PLAN section 6, as the numbers stand: the router against the best baseline of any kind\n"
            "  not worked out: the baselines without training are not stored yet (scripts/eval_fusion.py --store)") in out


def put_fusion(world, variant: str, **miou) -> None:
    """A stored result of scripts/eval_fusion.py --store, with the given mIoU per method."""
    path = world.repo / runs.fusion_report_path(variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"methods": {name: {"miou": value} for name, value in miou.items()}}), encoding="utf-8")


AS_STORED = {"spunet": 0.612, "cenet": 0.546, "mean_prob": 0.636, "mean_logprob": 0.625, "oracle": 0.716, "either_right": 0.716}
WITH_T = {"spunet": 0.612, "cenet": 0.546, "mean_prob": 0.633, "mean_logprob": 0.622, "class_weights": 0.6305,
          "global_weights": 0.634, "oracle": 0.714, "either_right": 0.717}


def second_part(out: str) -> list[str]:
    return out[out.index("the second comparison of PLAN section 6"):].splitlines()


def test_the_second_comparison_takes_the_best_baseline_of_any_kind(world, monkeypatch, capsys):
    for run_ in runs.grid():                                        # the best configuration: mean 63.10%, range 0.20
        world.put(run_["name"], report(made_up_miou(run_["lambda_route"], run_["tau"], run_["seed"]), seed=run_["seed"]))
    put_stacking(world)
    put_fusion(world, "as-stored", **AS_STORED)
    assert run(monkeypatch, "--table") == 0
    lines = second_part(capsys.readouterr().out)
    assert lines[1] == "  candidates on router_dev: mean mIoU (%) and range over the seeds (0 for a baseline without seeds)"
    assert lines[2:9] == ["      63.60   0.00  baseline 2, mean of probabilities, T = 1",
                          "      62.50   0.00  baseline 3, mean of log-probabilities, T = 1",
                          "      61.20   0.00  baseline 1, spunet alone",
                          "      55.07   0.30  stacking (baseline 6)",
                          "      54.87   0.10  stacking_residual (baseline 6b)",
                          "      54.60   0.00  baseline 1, cenet alone",
                          "  not in the checkpoint repo yet, so not among the candidates: baseline 2, mean of probabilities, "
                          "T_k; baseline 3, mean of log-probabilities, T_k; baseline 4, class-wise weights, T_k; baseline 5, "
                          "global weights, T_k; amvnet (baseline 7)"]
    assert lines[9] == "  best baseline so far: baseline 2, mean of probabilities, T = 1, mean 63.60%"
    assert lines[10] == ("  mean(router) - mean(baseline) = -0.50 points; the larger of the two ranges = 0.20 points; "
                         "the difference is NOT larger than that range")
    assert not any("oracle" in line or "either" in line for line in lines)      # ceilings are no baselines

    put_fusion(world, "temperatures", **WITH_T)
    put_fusion(world, "as-stored", **{**AS_STORED, "mean_prob": 0.620})
    assert run(monkeypatch, "--table") == 0
    lines = second_part(capsys.readouterr().out)
    assert sum("spunet alone" in line for line in lines) == 1                   # a single expert appears once
    assert lines[2] == "      63.40   0.00  baseline 5, global weights, T_k"
    assert "      63.05   0.00  baseline 4, class-wise weights, T_k" in lines
    assert "  not in the checkpoint repo yet, so not among the candidates: amvnet (baseline 7)" in lines
    assert ("  mean(router) - mean(baseline) = -0.30 points; the larger of the two ranges = 0.20 points; "
            "the difference is NOT larger than that range") in lines

    put_fusion(world, "temperatures", **{**WITH_T, "global_weights": 0.628, "mean_prob": 0.627, "class_weights": 0.626})
    assert run(monkeypatch, "--table") == 0
    lines = second_part(capsys.readouterr().out)
    assert "  best baseline so far: baseline 5, global weights, T_k, mean 62.80%" in lines
    assert ("  mean(router) - mean(baseline) = +0.30 points; the larger of the two ranges = 0.20 points; "
            "the difference is larger than that range") in lines

    put_stacking(world, {"stacking": (0.70, 0.70), "stacking_residual": (0.5, 0.5, 0.5)})   # only two seeds: not a candidate
    (world.repo / runs.report_path("stacking-seed2")).unlink()
    assert run(monkeypatch, "--table") == 0
    lines = second_part(capsys.readouterr().out)
    assert not any("stacking (baseline 6)" in line for line in lines[2:9]) and "best baseline so far: baseline 5" in lines[-2]


def test_baseline_7_is_a_candidate_of_the_second_comparison_but_never_the_stacking_of_the_first(world, monkeypatch, capsys):
    for run_ in runs.grid():
        world.put(run_["name"], report(made_up_miou(run_["lambda_route"], run_["tau"], run_["seed"]), seed=run_["seed"]))
    put_stacking(world)
    put_fusion(world, "as-stored", **AS_STORED)
    put_fusion(world, "temperatures", **WITH_T)
    for seed, miou in enumerate((0.640, 0.642, 0.641)):          # above the router and every other baseline
        world.put(f"amvnet-seed{seed}", report(miou, seed=seed, method="amvnet"))
    assert run(monkeypatch, "--table") == 0
    out = capsys.readouterr().out
    row = next(line for line in out.splitlines() if line.startswith("  amvnet (baseline 7) "))
    assert row.split("|")[1:3] == ["   64.00   64.20   64.10 ", "   64.10    0.20 "]
    assert "stacking with the higher mean: stacking (baseline 6), mean 55.07%, range 0.30" in out   # not baseline 7
    lines = second_part(out)
    assert lines[2] == "      64.10   0.20  amvnet (baseline 7)" and not any("not in the checkpoint repo yet" in l for l in lines)
    assert "  best baseline so far: amvnet (baseline 7), mean 64.10%" in lines
    assert ("  mean(router) - mean(baseline) = -1.00 points; the larger of the two ranges = 0.20 points; "
            "the difference is NOT larger than that range") in lines


def test_a_failed_run_does_not_stop_the_job_but_two_in_a_row_do(world, monkeypatch, capsys):
    world.fail = {"router-lambda0.1-tau1-seed0"}
    world.silent = {"router-lambda1-tau0.25-seed1"}                  # ends with exit code 0 but stores nothing: also a failure
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert len(world.launched) == 18                                 # each failure stood alone, so every run was tried
    assert "=== grid: router-lambda0.1-tau1-seed0 FAILED after 0.0 min (exit code 1, not in the checkpoint repo)" in out
    assert "=== grid: router-lambda1-tau0.25-seed1 FAILED after 0.0 min (exit code 0, not in the checkpoint repo)" in out
    assert "16 of 18 runs are in the checkpoint repo" in out and "runs in a row failed" not in out
    assert ("STOP: 2 runs of the grid are still missing (router-lambda0.1-tau1-seed0, router-lambda1-tau0.25-seed1). "
            "Start the job again.") in out
    assert "(2 of 3 seeds)" in out                                   # the two configurations with a missing seed say so
    row = next(line for line in out.splitlines() if line.startswith("  router, lambda_route 0.1, tau 1 "))
    assert row.split("|")[1] == "       -   61.30   61.40 " and row.endswith("(2 of 3 seeds)")
    assert "highest mean mIoU among the 4 configurations that have all seeds so far: lambda_route 1, tau 1:" in out

    world.fail, world.silent, world.launched = set(), set(), []
    assert run(monkeypatch) == 0                                     # started again: only the two missing runs are trained
    assert [command[2:] for command in world.launched] == [["--lambda-route", "0.1", "--tau", "1", "--seed", "0"],
                                                           ["--lambda-route", "1", "--tau", "0.25", "--seed", "1"]]
    assert "18 of 18 runs are in the checkpoint repo" in capsys.readouterr().out

    for name in ("router-lambda0.1-tau0.25-seed0", "router-lambda0.1-tau1-seed0", "router-lambda0.5-tau0.25-seed0"):
        (world.repo / runs.report_path(name)).unlink()
    world.fail, world.launched = {"router-lambda0.1-tau1-seed0", "router-lambda0.5-tau0.25-seed0"}, []
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert len(world.launched) == 3 and "=== grid: 2 runs in a row failed, so the job stops here." in out
    assert "STOP: 2 runs of the grid are still missing" in out


def test_a_run_counts_only_if_it_ended_well_and_is_stored(world, monkeypatch, capsys):
    world.late = {"router-lambda0.1-tau0.25-seed0", "router-lambda0.1-tau1-seed0"}     # stored, then exit code 1
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert "=== grid: router-lambda0.1-tau1-seed0 FAILED after 0.0 min (exit code 1, in the checkpoint repo)" in out
    assert len(world.launched) == 2 and "2 runs in a row failed, so the job stops here" in out
    assert "2 of 18 runs are in the checkpoint repo" in out and "STOP: 16 runs of the grid are still missing" in out


def test_a_training_is_a_process_of_its_own_and_its_exit_code_comes_back(monkeypatch, tmp_path):
    monkeypatch.undo()                                               # the real launch, not the stand-in of `world`
    marker = tmp_path / "ran.txt"
    code = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text(pathlib.Path.cwd().name); sys.exit(3)"
    assert router_grid.launch([sys.executable, "-c", code, str(marker)]) == 3
    assert marker.read_text() == _common.REPO.name                  # it runs in the repo folder
    assert router_grid.TRAIN.name == "train_router.py" and router_grid.TRAIN.exists()


def test_the_table_alone_trains_nothing_and_shows_what_is_stored_so_far(world, monkeypatch, capsys):
    assert run(monkeypatch, "--table") == 0                          # an empty repo
    out = capsys.readouterr().out
    assert "18 runs, 0 in the checkpoint repo, 18 not yet" in out and "0 of 18 runs are in the checkpoint repo" in out
    assert world.checks == [("checkpoints", False)]                  # reading is enough for the table

    world.put("router-lambda0.5-tau1-seed0", report(0.6373))
    world.put("router-lambda0.5-tau1-seed1", report(0.6391, seed=1))
    world.put("router-lambda1-tau0.25-seed0", report(0.64))
    world.put("stacking-seed0", report(0.549, method="stacking"))
    assert run(monkeypatch, "--table") == 0
    out = capsys.readouterr().out
    assert world.launched == [] and "3 of 18 runs are in the checkpoint repo" in out
    row = next(line for line in out.splitlines() if line.startswith("  router, lambda_route 0.5, tau 1 "))
    assert row.split("|")[1:3] == ["   63.73   63.91       - ", "   63.82    0.18 "] and row.endswith("(2 of 3 seeds)")
    assert next(line for line in out.splitlines() if line.startswith("  stacking (baseline 6) ")).endswith("(1 of 3 seeds)")
    assert [line.split() for line in out.splitlines() if line.split()[:1] == ["0.5/1"]] == [["0.5/1", "1/0.25"]] * 3   # three tables
    assert "no configuration has all 3 seeds yet, so none is chosen" in out and "PLAN section 6" not in out

    assert run(monkeypatch, "--table", "--seeds", 0) == 0            # with one seed the grid has six runs
    out = capsys.readouterr().out
    assert "6 runs, 2 in the checkpoint repo, 4 not yet" in out and "2 of 6 runs are in the checkpoint repo" in out
    assert "highest mean mIoU among the 2 configurations that have all seeds so far: lambda_route 1, tau 0.25: mean 64.00%" in out
    assert "mean(router) - mean(stacking) = +9.10 points; the larger of the two ranges = 0.00 points" in out
