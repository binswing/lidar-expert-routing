"""router/runs.py `ablations` and scripts/ablations.py: the runs of the RQ2 ablations (PLAN §10) and the job that
trains the missing ones. The reports here are made up; no model is trained (tests/test_router.py runs this job on
real reports)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from router import files, runs
from scripts import _common, ablations, gate2, hf_store
from test_router_grid import report

MAIN = (0.6382, 0.6386, 0.6389)   # the router of Gate 2 (lambda_route 1, tau 1): mean 63.86%, range 0.07
MADE_UP = {   # mIoU of seeds 0, 1, 2 for each ablation
    "lambda_route 0 (no L_route)": (0.6360, 0.6365, 0.6362),     # mean 63.62: lower by 0.23, more than 0.07
    "lambda_balance 0 (no L_bal)": MAIN,                          # exactly the router of Gate 2
    "without the geometry inputs": (0.6380, 0.6390, 0.6385),     # mean 63.85: within the ranges (0.10)
    "without the uncertainty inputs": (0.6200, 0.6210, 0.6190),  # mean 62.00: lower
    "T_k = 1": (0.6400, 0.6402, 0.6401),                         # mean 64.01: higher by 0.14, more than 0.07
    "tau 0.1": (0.6380, 0.6381, 0.6379), "tau 0.5": (0.6384, 0.6386, 0.6388),   # seed 1 alone equals the router of Gate 2
    "tau 2": (0.6390, 0.6390, 0.6390), "tau 4": (0.6370, 0.6371, 0.6372)}
GRID_TAU = {0.25: (0.6383, 0.6383, 0.6383), 1.0: MAIN}         # the grid's runs at lambda_route 1


def test_the_ablations_are_the_27_runs_agreed_on_18_nov():
    plan = runs.ablations(1.0, 1.0)
    assert len(plan) == 27 and len({run["name"] for run in plan}) == 27
    assert [run["seed"] for run in plan] == [0] * 9 + [1] * 9 + [2] * 9        # every ablation with seed 0 first
    assert [run["ablation"] for run in plan[:9]] == list(MADE_UP)
    assert [run["name"] for run in plan[:9]] == [
        "router-lambda0-tau1-seed0", "router-lambda1-tau1-balance0-seed0", "router-lambda1-tau1-without-geometry-seed0",
        "router-lambda1-tau1-without-uncertainty-seed0", "router-lambda1-tau1-temperature1-seed0",
        "router-lambda1-tau0.1-seed0", "router-lambda1-tau0.5-seed0", "router-lambda1-tau2-seed0", "router-lambda1-tau4-seed0"]
    assert [run["arguments"] for run in plan[:5]] == [
        ["--lambda-route", "0", "--tau", "1", "--seed", "0"],
        ["--lambda-route", "1", "--tau", "1", "--seed", "0", "--lambda-balance", "0"],
        ["--lambda-route", "1", "--tau", "1", "--seed", "0", "--without", "geometry"],
        ["--lambda-route", "1", "--tau", "1", "--seed", "0", "--without", "uncertainty"],
        ["--lambda-route", "1", "--tau", "1", "--seed", "0", "--unit-temperatures"]]
    assert plan[-1]["arguments"] == ["--lambda-route", "1", "--tau", "4", "--seed", "2"]
    # each changes one thing; every other setting is that of the router of Gate 2
    for run in plan:
        changed = {key for key, value in (("lambda_route", 1.0), ("tau", 1.0), ("lambda_balance", runs.LAMBDA_BALANCE),
                                          ("without", None), ("unit_temperatures", False)) if run[key] != value}
        assert len(changed) == 1, run
    assert {run["tau"] for run in plan} == {1.0, *runs.TAU_SWEEP} and runs.TAU_SWEEP == (0.1, 0.5, 2.0, 4.0)
    # none of them is a run of the grid, and none of the grid is one of them
    assert not {run["name"] for run in plan} & {run["name"] for run in runs.grid()}
    # around another configuration the sweep leaves out the tau it already has
    other = runs.ablations(0.5, 0.5, seeds=(0,))
    assert len(other) == 8 and other[0]["name"] == "router-lambda0-tau0.5-seed0"
    assert [run["tau"] for run in other if run["ablation"].startswith("tau")] == [0.1, 2.0, 4.0]
    assert runs.run_name(1, 1, 0, without="geometry", unit_temperatures=True) == "router-lambda1-tau1-without-geometry-temperature1-seed0"
    with pytest.raises(ValueError, match="unknown group of inputs"):
        runs.run_name(1, 1, 0, without="colour")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A folder that stands in for the checkpoint repo, holding the Gate 2 result and the grid's runs at
    lambda_route 1; stand-ins for the two scripts the job starts. A training writes its made-up report, unless
    its run is in `fail`; the statistics at T = 1 are written unless `stats_fail`."""
    repo = tmp_path / "repo"
    state = SimpleNamespace(repo=repo, launched=[], fail=set(), silent=set(), stats_fail=False, checks=[])
    values = {run["name"]: MADE_UP[run["ablation"]][run["seed"]] for run in runs.ablations(1.0, 1.0)}

    def put(name: str, content: dict) -> None:
        path = repo / runs.report_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")

    def put_gate2(lambda_route: float = 1.0, tau: float = 1.0) -> None:
        (repo / gate2.STORED).parent.mkdir(parents=True, exist_ok=True)
        (repo / gate2.STORED).write_text(json.dumps({"choices": {"router": {"lambda_route": lambda_route, "tau": tau}}}))

    def download(kind: str, name: str, local_dir: Path) -> Path:
        assert kind == "checkpoints"
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / name).read_bytes())
        return target

    parser = argparse.ArgumentParser()   # the options of scripts/train_router.py that the job uses
    for option, kind in (("--lambda-route", float), ("--tau", float), ("--seed", int)):
        parser.add_argument(option, type=kind, required=True)
    parser.add_argument("--lambda-balance", type=float, default=runs.LAMBDA_BALANCE)
    parser.add_argument("--without", choices=runs.WITHOUT)
    parser.add_argument("--unit-temperatures", action="store_true")

    def launch(command: list[str]) -> int:
        state.launched.append(command)
        assert command[0] == sys.executable
        if command[1] == str(ablations.FIT_STATS):
            assert command[2:] == ["--unit-temperatures"]
            if state.stats_fail:
                return 1
            (repo / files.FEATURE_STATS_UNIT).parent.mkdir(parents=True, exist_ok=True)
            (repo / files.FEATURE_STATS_UNIT).write_text("{}")
            return 0
        assert command[1] == str(ablations.TRAIN)
        given = parser.parse_args(command[2:])
        name = runs.run_name(given.lambda_route, given.tau, given.seed, given.lambda_balance, without=given.without,
                             unit_temperatures=given.unit_temperatures)
        if name in state.fail:
            return 1
        if name not in state.silent:   # a run in `silent` ends with exit code 0 but stores nothing
            put(name, report(values[name], seed=given.seed))
        return 0

    def check(kind: str, write: bool = True) -> dict:
        state.checks.append((kind, write))
        return {"repo": "someone/fake", "private": True}

    monkeypatch.setattr(hf_store, "check", check)
    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*")
                                                                 if p.is_file()))
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(ablations, "launch", launch)
    put_gate2()
    for tau, per_seed in GRID_TAU.items():
        for seed, miou in enumerate(per_seed):
            put(runs.run_name(1.0, tau, seed), report(miou, seed=seed))
    state.put, state.put_gate2 = put, put_gate2
    return state


def run(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["ablations.py", *map(str, argv)])
    return _common.run_masked(ablations.main)


def row(out: str, label: str) -> str:
    return next(line for line in out.splitlines() if line.startswith(f"  {label} ") and "|" in line)


def test_the_job_computes_the_statistics_at_t_1_once_then_trains_the_missing_runs_in_order(world, monkeypatch, capsys):
    assert run(monkeypatch) == 0
    out = capsys.readouterr().out
    plan = runs.ablations(1.0, 1.0)
    assert "around the router of Gate 2, lambda_route 1, tau 1: 27 runs, 0 in the checkpoint repo, 27 not yet" in out
    assert world.launched[0] == [sys.executable, str(ablations.FIT_STATS), "--unit-temperatures"]
    assert world.launched[1:] == [[sys.executable, str(ablations.TRAIN), *item["arguments"]] for item in plan]
    assert world.checks == [("checkpoints", True)]
    assert "=== ablations: the input statistics at T = 1 are stored as router/feature_stats_t1.json ===" in out
    assert ("=== ablations: run 1 of 27, router-lambda0-tau1-seed0 (lambda_route 0 (no L_route), seed 0), started "
            in out)
    assert "=== ablations: router-lambda0-tau1-seed0 stored after 0.0 min, mIoU 63.60%; 26 runs left, about 0.0 h ===" in out
    assert "=== ablations: router-lambda1-tau4-seed2 stored after 0.0 min, mIoU 63.72%; that was the last one ===" in out
    assert "FAILED" not in out and "STOP" not in out and out.isascii()

    assert "=== the RQ2 ablations on router_dev (PLAN section 10): 27 of 27 runs are in the checkpoint repo" in out
    head = next(line for line in out.splitlines() if "seed 0" in line and "larger" in line)
    assert head.split() == ["|", "seed", "0", "seed", "1", "seed", "2", "|", "mean", "range", "|", "diff", "larger", "|"]
    assert row(out, "router of Gate 2").split("|")[1:] == ["   63.82   63.86   63.89 ", "   63.86    0.07 ", ""]
    assert row(out, "lambda_route 0 (no L_route)").split("|")[1:] == [
        "   63.60   63.65   63.62 ", "   63.62    0.05 ", "   -0.23    0.07 ", " lower"]
    assert row(out, "lambda_balance 0 (no L_bal)").split("|")[3:] == [
        "   +0.00    0.07 ", " within the ranges; the same in every seed"]
    assert row(out, "without the geometry inputs").split("|")[3:] == ["   -0.01    0.10 ", " within the ranges"]
    assert row(out, "without the uncertainty inputs").split("|")[4] == " lower"
    assert row(out, "T_k = 1").split("|")[3:] == ["   +0.15    0.07 ", " higher"]
    assert row(out, "tau 2").split("|")[3:] == ["   +0.04    0.07 ", " within the ranges"]
    assert row(out, "tau 0.5").split("|")[3:] == ["   +0.00    0.07 ", " within the ranges"]   # one equal seed is not all
    assert len(row(out, "T_k = 1").split("|")[0]) == len(head.split("|")[0])     # the columns line up

    sweep = out[out.index("the tau sweep at lambda_route 1 (tau 0.25, 1 from the grid)"):].splitlines()
    assert [line.split()[:4] for line in sweep[1:7]] == [
        ["tau", "0.1", "63.80", "0.02"], ["tau", "0.25", "63.83", "0.00"], ["tau", "0.5", "63.86", "0.04"],
        ["tau", "1", "63.86", "0.07"], ["tau", "2", "63.90", "0.00"], ["tau", "4", "63.71", "0.02"]]
    assert sweep[4].endswith("<- the router of Gate 2")
    lines = out.splitlines()
    columns = next(line for line in lines if line.split() == ["Gate", "2", "lr", "0", "lb", "0", "-geom", "-unc", "T", "=", "1"])
    assert columns
    car = next(line for line in lines if line.startswith("  car ")).split()[-6:]
    assert [car[i] for i in (0, 1, 2, 4, 5)] == ["83.9", "83.6", "83.9", "82.0", "84.0"]     # IoU of car = mIoU + 0.2
    assert next(line for line in lines if line.startswith("  only cenet right: larger weight on cenet, % ")).split()[-6:] == ["75.0"] * 6
    assert next(line for line in lines if line.startswith("  mean weight on spunet, 10+ m ")).split()[-6:] == ["0.515"] * 6
    other = row(out[out.index("means over the seeds"):], "lambda_route 0 (no L_route)").split("|")[1].split()
    assert other == ["62.62", "43.62", "89.00", "2.00", "0.4000", "10.5", "0.0440", "0.0020", "0.500"]

    world.launched = []
    assert run(monkeypatch) == 0                                                  # started again: nothing is left to do
    out = capsys.readouterr().out
    assert world.launched == [] and "27 runs, 27 in the checkpoint repo, 0 not yet" in out


def test_without_a_stored_gate_2_nothing_is_trained(world, monkeypatch, capsys):
    (world.repo / gate2.STORED).unlink()
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert "STOP: the checkpoint repo holds no Gate 2 result (router/gate2.json)" in out and world.launched == []
    assert run(monkeypatch, "--table") == 1 and world.launched == []


def test_the_ablations_follow_the_configuration_stored_at_gate_2(world, monkeypatch, capsys):
    world.put_gate2(0.5, 0.25)
    assert run(monkeypatch, "--table") == 0
    out = capsys.readouterr().out
    assert "around the router of Gate 2, lambda_route 0.5, tau 0.25: 27 runs, 0 in the checkpoint repo" in out
    assert "the router of Gate 2 is not in the checkpoint repo (router/runs/router-lambda0.5-tau0.25-seed0/ ...)" in out
    assert world.launched == [] and world.checks == [("checkpoints", False)]     # reading is enough for the table


def test_when_the_statistics_at_t_1_fail_only_the_runs_at_t_1_are_left_out(world, monkeypatch, capsys):
    world.stats_fail = True
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert "=== ablations: the input statistics at T = 1 FAILED (exit code 1); the 3 runs at T = 1 are left out" in out
    trained = [command[2:] for command in world.launched[1:]]
    assert len(trained) == 24 and not any("--unit-temperatures" in command for command in trained)
    assert ("STOP: 3 ablation runs are still missing (router-lambda1-tau1-temperature1-seed0, "
            "router-lambda1-tau1-temperature1-seed1, router-lambda1-tau1-temperature1-seed2). Start the job again.") in out
    assert row(out, "T_k = 1").endswith("| not in the checkpoint repo yet")

    world.stats_fail, world.launched = False, []
    assert run(monkeypatch) == 0                                                  # started again: the statistics, then the three
    assert [command[1] for command in world.launched] == [str(ablations.FIT_STATS)] + [str(ablations.TRAIN)] * 3


def test_a_failed_run_does_not_stop_the_job_but_two_in_a_row_do(world, monkeypatch, capsys):
    (world.repo / files.FEATURE_STATS_UNIT).parent.mkdir(parents=True, exist_ok=True)
    (world.repo / files.FEATURE_STATS_UNIT).write_text("{}")                     # stored already: not computed again
    world.fail = {"router-lambda1-tau1-without-geometry-seed0"}
    world.silent = {"router-lambda1-tau2-seed1"}                                 # exit code 0, nothing stored: also a failure
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert "=== ablations: router-lambda1-tau2-seed1 FAILED after 0.0 min (exit code 0, not in the checkpoint repo)" in out
    assert "router-lambda1-tau2-seed1 stored after" not in out
    world.silent = set()
    assert str(ablations.FIT_STATS) not in [command[1] for command in world.launched] and len(world.launched) == 27
    assert "=== ablations: router-lambda1-tau1-without-geometry-seed0 FAILED after 0.0 min (exit code 1, not in" in out
    assert "runs in a row failed" not in out
    line = row(out, "without the geometry inputs")
    assert line.split("|")[1] == "       -   63.90   63.85 " and line.split("|")[3] == "       -       - "
    assert line.split("|")[4] == " not every seed yet   (2 of 3 seeds)"

    for name in ("router-lambda0-tau1-seed1", "router-lambda1-tau1-balance0-seed1"):
        (world.repo / runs.report_path(name)).unlink()
    world.fail |= {"router-lambda0-tau1-seed1", "router-lambda1-tau1-balance0-seed1"}   # the run that failed above, then these
    world.launched = []
    assert run(monkeypatch) == 1
    out = capsys.readouterr().out
    assert [command[2:][:6] for command in world.launched] == [["--lambda-route", "1", "--tau", "1", "--seed", "0"],
                                                               ["--lambda-route", "0", "--tau", "1", "--seed", "1"]]
    assert "=== ablations: 2 runs in a row failed, so the job stops here." in out
    assert "STOP: 4 ablation runs are still missing" in out


def test_the_table_alone_trains_nothing(world, monkeypatch, capsys):
    world.put("router-lambda0-tau1-seed0", report(0.6360))
    assert run(monkeypatch, "--table") == 0
    out = capsys.readouterr().out
    assert world.launched == [] and world.checks == [("checkpoints", False)]
    assert "1 of 27 runs are in the checkpoint repo" in out
    line = row(out, "lambda_route 0 (no L_route)")
    assert line.split("|")[1:3] == ["   63.60       -       - ", "   63.60    0.00 "] and "not every seed yet" in line
    assert row(out, "without the uncertainty inputs").endswith("| not in the checkpoint repo yet")
    assert "  tau 4      not in the checkpoint repo yet" in out
    assert out.isascii()
