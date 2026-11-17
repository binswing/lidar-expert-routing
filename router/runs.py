"""The runs of the router grid, their names, and what several seeds say together (docs/PLAN.md §6, §7).

The grid of the plan is lambda_route in {0.1, 0.5, 1} times tau in {0.25, 1}, each
with seeds 0, 1 and 2: 18 runs. A finished run is kept in the checkpoint repo under
router/runs/<name>/ with its report.json (scripts/_fusion_run.py). This module names
the runs, pulls the numbers of the tables out of a report, and takes the mean and
the range (largest minus smallest) over the seeds, which is what the decision rule
of §6 compares. Needs no torch.
"""
from __future__ import annotations

FOLDER = "router/runs"   # in the checkpoint repo and under results/
REPORT = "report.json"

LAMBDA_ROUTE = (0.1, 0.5, 1.0)
TAU = (0.25, 1.0)
SEEDS = (0, 1, 2)
LAMBDA_BALANCE, BALANCE_FLOOR = 0.1, 0.5   # the plan's defaults
STACKING = {"stacking": "baseline 6", "stacking_residual": "baseline 6b"}
LOSS_PARTS = ("loss", "cross_entropy", "lovasz", "route", "balance")   # in the epoch records of a run


def run_name(lambda_route: float, tau: float, seed: int, lambda_balance: float = LAMBDA_BALANCE,
             balance_floor: float = BALANCE_FLOOR) -> str:
    """The name of a router run. lambda_balance and the floor appear only when they are not the plan's defaults."""
    return (f"router-lambda{lambda_route:g}-tau{tau:g}"
            + (f"-balance{lambda_balance:g}" if lambda_balance != LAMBDA_BALANCE else "")
            + (f"-floor{balance_floor:g}" if balance_floor != BALANCE_FLOOR else "")
            + f"-seed{seed}")


def report_path(name: str) -> str:
    """Where a run's report is in the checkpoint repo."""
    return f"{FOLDER}/{name}/{REPORT}"


def grid(seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    """Every run of the grid in the order it is trained: all six configurations with the first seed, then the next seed."""
    return [{"lambda_route": lambda_route, "tau": tau, "seed": seed, "name": run_name(lambda_route, tau, seed)}
            for seed in seeds for lambda_route in LAMBDA_ROUTE for tau in TAU]


def numbers(report: dict) -> dict[str, float | None]:
    """The numbers of one run's report that the tables show, under short keys. A value the report gives as n/a is None."""
    dev = report["dev"]
    out = {"miou": dev["miou"], "miou_seen": dev["miou_seen_classes"], "accuracy": dev["accuracy"], "far": dev["far"]["miou"],
           "ece": dev["ece"], "nll": dev["nll"], "brier": dev["brier"], "train_minutes": report["train_seconds"] / 60}
    out.update({f"iou/{name}": value for name, value in dev["iou"].items()})
    out.update({f"bin/{i}": b["miou"] for i, b in enumerate(dev["range_bins"])})
    history = report.get("history") or []   # one record per epoch: the mean loss per scan and its parts
    for key in LOSS_PARTS:
        if history and key in history[0]:
            out[f"first/{key}"], out[f"last/{key}"] = history[0][key], history[-1][key]
    if history and "balance" in history[0]:
        out["balance_max"] = max(record["balance"] for record in history)   # 0 if L_bal never acted
    routing = report.get("routing")   # only the router has it
    if routing:
        for expert in routing["experts"]:
            out[f"weight/{expert}"] = routing["mean_weight"][expert]
            out.update({f"weight_bin/{i}/{expert}": b["mean_weight"][expert] for i, b in enumerate(routing["range_bins"])})
        for outcome, row in routing["outcomes"].items():
            out[f"{outcome}/share"] = row["share_of_points"]
            out[f"{outcome}/fused_right"] = row["fused_right"]
            for expert in routing["experts"]:
                out[f"{outcome}/weight/{expert}"] = row["mean_weight"][expert]
                out[f"{outcome}/larger/{expert}"] = row["larger_weight_on"][expert]
    return out


def over_seeds(reports: dict[int, dict]) -> dict[str, dict]:
    """{key: {"values": {seed: value}, "mean", "range"}} over the seeds given.

    The range is the largest minus the smallest value (PLAN §6). The mean and the range of a key are None
    if any seed has no value for it (a class without a labelled point).
    """
    per_seed = {seed: numbers(report) for seed, report in sorted(reports.items())}
    out = {}
    for key in next(iter(per_seed.values()), {}):
        values = {seed: row.get(key) for seed, row in per_seed.items()}
        known = None not in values.values()
        out[key] = {"values": values,
                    "mean": sum(values.values()) / len(values) if known else None,
                    "range": max(values.values()) - min(values.values()) if known else None}
    return out


def decision(router: dict, baseline: dict) -> dict:
    """The rule of PLAN §6 on one metric: mean(router) - mean(baseline) > max(range(router), range(baseline)).

    Both arguments are one key's entry of `over_seeds`. A baseline without seeds has range 0.
    """
    difference = router["mean"] - baseline["mean"]
    largest = max(router["range"], baseline["range"])
    return {"difference": difference, "largest_range": largest, "holds": difference > largest}


def best(summaries: dict, seeds: tuple[int, ...] = SEEDS):
    """The key of the summary with the highest mean mIoU among those that have every seed; None if there is none."""
    complete = [key for key, summary in summaries.items() if set(summary["miou"]["values"]) == set(seeds)]
    return max(complete, key=lambda key: summaries[key]["miou"]["mean"]) if complete else None
