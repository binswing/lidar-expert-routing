"""Train every run of the router grid that is not stored yet, and show all of them together (docs/PLAN.md §7).

    python scripts/router_grid.py            # trains the missing runs one after another, then prints the tables
    python scripts/router_grid.py --table    # only the tables of the runs stored so far; trains nothing, needs no GPU

The grid is lambda_route in {0.1, 0.5, 1} times tau in {0.25, 1} with seeds 0, 1, 2
(router/runs.py): 18 runs of about 11.5 minutes each. It is meant to run as a
background job (scripts/molab/job.py).

Each run is one call of scripts/train_router.py, which stores the run in the
checkpoint repo when it ends. A run that is already there is not started, so the
job can be started again at any time, for example in a new session, and carries on
with the runs that are missing; at most the run that was being trained is lost.
All six configurations are trained with seed 0 first, then with seed 1, then with
seed 2. If a run fails the next one is tried; after two failures in a row the job
stops.

The tables come from the stored reports, with their exact values: the mIoU of every
seed, the mean and the range over the seeds of each configuration, the other
scores, and what the router does with its weights. The two stacking baselines are
shown beside them, and the rule of PLAN §6 is worked out for the configuration with
the highest mean mIoU, as the numbers stand: against the better stacking baseline
(the primary claim) and against the best baseline of any kind among those stored
(the second comparison; baselines 1 to 5 come from scripts/eval_fusion.py --store).
The rule itself is applied at Gate 2.

Ends with exit code 0 when every run of the grid is stored (--table: always).
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from router import runs  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import REPO, run_masked  # noqa: E402

TRAIN = Path(__file__).resolve().parent / "train_router.py"
FAILURES_IN_A_ROW = 2   # the job stops after this many runs failed one after another
LABEL, WIDE = 36, 52    # widths of the first column


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def launch(command: list[str]) -> int:
    """Run one training as its own process. What it prints goes where this script's output goes."""
    return subprocess.run(command, cwd=REPO).returncode


def stored() -> set[str]:
    return set(hf_store.listing("checkpoints"))


def fetch(names: list[str], listing: set[str], folder: Path) -> dict[str, dict]:
    """The reports of those of `names` that are in the checkpoint repo."""
    return {name: json.loads(hf_store.download("checkpoints", runs.report_path(name), folder).read_text(encoding="utf-8"))
            for name in names if runs.report_path(name) in listing}


def train(missing: list[dict], folder: Path) -> None:
    """Train the runs one after another. A run counts only once its report is in the checkpoint repo."""
    failures, minutes = 0, []
    for index, run in enumerate(missing, start=1):
        print(f"\n=== grid: run {index} of {len(missing)}, {run['name']}, started {now()} ===", flush=True)
        started = time.time()
        code = launch([sys.executable, str(TRAIN), "--lambda-route", f"{run['lambda_route']:g}", "--tau", f"{run['tau']:g}",
                       "--seed", str(run["seed"])])
        spent = (time.time() - started) / 60
        report = fetch([run["name"]], stored(), folder).get(run["name"])
        if code == 0 and report is not None:
            failures = 0
            minutes.append(spent)
            left = len(missing) - index
            ahead = (f"{left} runs left, about {left * sum(minutes) / len(minutes) / 60:.1f} h" if left
                     else "that was the last one")
            print(f"=== grid: {run['name']} stored after {spent:.1f} min, mIoU {100 * report['dev']['miou']:.2f}%; {ahead} ===",
                  flush=True)
            continue
        failures += 1
        print(f"=== grid: {run['name']} FAILED after {spent:.1f} min (exit code {code}, "
              f"{'in' if report is not None else 'not in'} the checkpoint repo); what it printed is above ===", flush=True)
        if failures == FAILURES_IN_A_ROW:
            print(f"=== grid: {failures} runs in a row failed, so the job stops here. Fix the reason, then start it again ===",
                  flush=True)
            return


def percent(value: float | None, width: int = 8, digits: int = 2) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{100 * value:{width}.{digits}f}"


def plain(value: float | None, width: int = 8, digits: int = 3) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{value:{width}.{digits}f}"


def show(listing: set[str], seeds: tuple[int, ...], folder: Path) -> bool:
    """Print the tables of the stored runs. Returns True if every run of the grid is stored."""
    plan = runs.grid(seeds)
    reports = fetch([run["name"] for run in plan], listing, folder)
    print(f"\n=== the router grid on router_dev: {len(reports)} of {len(plan)} runs are in the checkpoint repo ===")
    if not reports:
        return False
    configurations = {}   # (lambda_route, tau) -> {seed: report}
    for lambda_route in runs.LAMBDA_ROUTE:
        for tau in runs.TAU:
            found = {seed: reports[name] for seed in seeds if (name := runs.run_name(lambda_route, tau, seed)) in reports}
            if found:
                configurations[(lambda_route, tau)] = found
    summaries = {key: runs.over_seeds(found) for key, found in configurations.items()}
    baselines = {}   # every learned baseline with at least one stored seed
    for method in runs.LEARNED:
        found = fetch([f"{method}-seed{seed}" for seed in seeds], listing, folder)
        if found:
            baselines[method] = runs.over_seeds({report["seed"]: report for report in found.values()})

    first = next(iter(reports.values()))
    far = f"{first['dev']['far']['from_m']:g} m"
    print("mIoU over the 19 classes (%): every seed, then the mean and the range (largest - smallest) over the seeds.")
    print(f"After that, means over the seeds: mIoU over the 17 router-side classes, mIoU at {far} and more, point accuracy,")
    print("ECE (all in %), NLL, and the training time in minutes.")
    print(f"  {'':<{LABEL}}|" + "".join(f"{f'seed {seed}':>8}" for seed in seeds)
          + f" |{'mean':>8}{'range':>8} |{'mIoU-17':>8}{far + '+':>8}{'acc':>8}{'ECE':>8}{'NLL':>8}{'min':>8}")

    def row(label: str, summary: dict) -> None:
        miou = summary["miou"]
        cells = "".join(percent(miou["values"][seed]) if seed in miou["values"] else f"{'-':>8}" for seed in seeds)
        print(f"  {label:<{LABEL}}|{cells} |{percent(miou['mean'])}{percent(miou['range'])} |"
              f"{percent(summary['miou_seen']['mean'])}{percent(summary['far']['mean'])}{percent(summary['accuracy']['mean'])}"
              f"{percent(summary['ece']['mean'])}{plain(summary['nll']['mean'], digits=4)}"
              f"{plain(summary['train_minutes']['mean'], digits=1)}"
              + ("" if len(miou["values"]) == len(seeds) else f"   ({len(miou['values'])} of {len(seeds)} seeds)"))

    for (lambda_route, tau), summary in summaries.items():
        row(f"router, lambda_route {lambda_route:g}, tau {tau:g}", summary)
    for method, summary in baselines.items():
        row(f"{method} ({runs.LEARNED[method]})", summary)

    columns = list(summaries)
    head = "".join(f"{f'{lambda_route:g}/{tau:g}':>10}" for lambda_route, tau in columns)

    def table(rows: list[tuple], width: int) -> None:
        """One line per row (label, key, how to print a value). A value is the mean over the seeds, or what a
        fourth entry of the row makes of the seeds' values."""
        print(f"  {'':<{width}}{head}")
        for label, key, cell, *of_values in rows:
            entries = [summaries[column][key] for column in columns]
            print(f"  {label:<{width}}" + "".join(
                cell(of_values[0](list(entry["values"].values())) if of_values else entry["mean"]) for entry in entries))

    def share(value):   # a share, in % with one decimal
        return percent(value, 10, 1)

    def weight(value):
        return plain(value, 10, 3)

    def loss(value):
        return plain(value, 10, 4)

    bins = [f"{b['from_m']:g}" + ("+" if b["to_m"] is None else f"-{b['to_m']:g}") + " m" for b in first["dev"]["range_bins"]]
    print("\nmIoU per range bin and IoU per class (%), mean over the seeds; columns: lambda_route/tau")
    table([*[(label, f"bin/{i}", share) for i, label in enumerate(bins)], (f"{far} and more", "far", share),
           *[(name, f"iou/{name}", share) for name in first["dev"]["iou"]]], LABEL)

    routing = first.get("routing")
    if routing:
        one, two = routing["experts"]
        rows = [(f"mean weight on {one}, all points", f"weight/{one}", weight),
                *[(f"mean weight on {one}, {label}", f"weight_bin/{i}/{one}", weight) for i, label in enumerate(bins)]]
        for outcome in routing["outcomes"]:
            shown = two if outcome == f"only_{two}_right" else one
            text = outcome.replace("_", " ")
            rows += [(f"{text}: % of the points", f"{outcome}/share", share),
                     (f"{text}: mean weight on {shown}", f"{outcome}/weight/{shown}", weight),
                     (f"{text}: larger weight on {shown}, %", f"{outcome}/larger/{shown}", share),
                     (f"{text}: fused prediction right, %", f"{outcome}/fused_right", share)]
        print("\nwhat the router does with its weights (the two weights of a point sum to 1), mean over the seeds; columns as above")
        table(rows, WIDE)
        print("\ntraining loss per scan (mean of an epoch), mean over the seeds; columns as above")
        table([("L (all terms, weighted), first epoch", "first/loss", loss), ("L (all terms, weighted), last epoch", "last/loss", loss),
               ("L_route, first epoch", "first/route", loss), ("L_route, last epoch", "last/route", loss),
               ("L_bal, last epoch", "last/balance", loss),
               ("L_bal, largest of any epoch and any seed", "balance_max", loss, max)], WIDE)

    print()
    complete = [key for key in summaries if set(summaries[key]["miou"]["values"]) == set(seeds)]
    winner = runs.best(summaries, seeds)
    if winner is None:
        print(f"no configuration has all {len(seeds)} seeds yet, so none is chosen")
        return False
    miou = summaries[winner]["miou"]
    among = ("" if len(complete) == len(runs.LAMBDA_ROUTE) * len(runs.TAU)
             else f" among the {len(complete)} configurations that have all seeds so far")
    print(f"highest mean mIoU{among}: lambda_route {winner[0]:g}, tau {winner[1]:g}: mean {100 * miou['mean']:.2f}%, "
          f"range {100 * miou['range']:.2f} over {len(seeds)} seeds")
    stacking = runs.best({method: summary for method, summary in baselines.items() if method in runs.STACKING}, seeds)
    if stacking is None:
        print("the stacking baselines do not have all seeds in the checkpoint repo, so the rule of PLAN section 6 is not worked out")
    else:
        base = baselines[stacking]["miou"]
        rule = runs.decision(miou, base)
        print("PLAN section 6 as the numbers stand (the rule is applied at Gate 2, which fixes the configuration and the stacking variant):")
        print(f"  stacking with the higher mean: {stacking} ({runs.STACKING[stacking]}), mean {100 * base['mean']:.2f}%, "
              f"range {100 * base['range']:.2f}")
        print(f"  mean(router) - mean(stacking) = {100 * rule['difference']:+.2f} points; the larger of the two ranges = "
              f"{100 * rule['largest_range']:.2f} points; the difference is {'larger' if rule['holds'] else 'NOT larger'} than that range")
    second(miou, baselines, listing, seeds, folder)
    return len(reports) == len(plan)


def second(router: dict, baselines: dict, listing: set[str], seeds: tuple[int, ...], folder: Path) -> None:
    """The second comparison of PLAN section 6, as the numbers stand: the router against the best baseline of any kind."""
    fixed = {variant: json.loads(hf_store.download("checkpoints", runs.fusion_report_path(variant), folder)
                                 .read_text(encoding="utf-8"))
             for variant in runs.FUSION_VARIANTS if runs.fusion_report_path(variant) in listing}
    print("the second comparison of PLAN section 6, as the numbers stand: the router against the best baseline of any kind")
    if not fixed:
        print("  not worked out: the baselines without training are not stored yet (scripts/eval_fusion.py --store)")
        return
    candidates = runs.fixed_candidates(fixed)
    for method, summary in baselines.items():
        if set(summary["miou"]["values"]) == set(seeds):
            candidates[f"{method} ({runs.LEARNED[method]})"] = summary
    print("  candidates on router_dev: mean mIoU (%) and range over the seeds (0 for a baseline without seeds)")
    for label, summary in sorted(candidates.items(), key=lambda item: -item[1]["miou"]["mean"]):
        print(f"    {100 * summary['miou']['mean']:7.2f} {100 * summary['miou']['range']:6.2f}  {label}")
    missing = [label for label in runs.EXPECTED if label not in candidates]
    if missing:
        print("  not in the checkpoint repo yet, so not among the candidates: " + "; ".join(missing))
    label = max(candidates, key=lambda key: candidates[key]["miou"]["mean"])
    rule = runs.decision(router, candidates[label]["miou"])
    print(f"  best baseline so far: {label}, mean {100 * candidates[label]['miou']['mean']:.2f}%")
    print(f"  mean(router) - mean(baseline) = {100 * rule['difference']:+.2f} points; the larger of the two ranges = "
          f"{100 * rule['largest_range']:.2f} points; the difference is {'larger' if rule['holds'] else 'NOT larger'} than that range")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true", help="only show the stored runs; train nothing")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(runs.SEEDS), help="the seeds of the grid (default: 0 1 2)")
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    found = hf_store.check("checkpoints", write=not args.table)
    print(f"checkpoint repo: {found['repo']} (private)", flush=True)
    plan = runs.grid(seeds)
    listing = stored()
    missing = [run for run in plan if runs.report_path(run["name"]) not in listing]
    print(f"the router grid (PLAN section 7): {len(plan)} runs, {len(plan) - len(missing)} in the checkpoint repo, "
          f"{len(missing)} not yet", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        if missing and not args.table:
            train(missing, Path(folder))
            listing = stored()
        complete = show(listing, seeds, Path(folder))
    if args.table:
        return 0
    if not complete:
        still = [run["name"] for run in plan if runs.report_path(run["name"]) not in listing]
        print(f"STOP: {len(still)} runs of the grid are still missing ({', '.join(still)}). Start the job again.")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
