"""Train the RQ2 ablations of the router that are not stored yet, and show them beside the router of Gate 2
(docs/PLAN.md §10).

    python scripts/ablations.py            # trains the missing runs one after another, then prints the tables
    python scripts/ablations.py --table    # only the tables of the runs stored so far; trains nothing, needs no GPU

Each ablation changes one thing in the router configuration fixed at Gate 2 (read from
router/gate2.json in the checkpoint repo: lambda_route 1, tau 1 on 18 Nov) and is
trained with seeds 0, 1, 2 like the grid (router/runs.py `ablations`):

    lambda_route 0                  no routing loss (tau then does nothing)
    lambda_balance 0                no balance loss
    without the geometry inputs     range, elevation, intensity and density left out: 9 inputs
    without the uncertainty inputs  each expert's max probability, entropy and margin, their
                                    disagreement and JS divergence left out: 5 inputs
                                    (lost_pixel stays in both)
    T_k = 1                         both experts at T = 1, for the inputs, the routing targets
                                    and the fused prediction, with the input statistics
                                    computed on router_train at T = 1
    tau 0.1, 0.5, 2, 4              beside the grid's 0.25 and 1

27 runs; the grid's runs took 14 to 19.5 minutes each. Meant as a background job
(scripts/molab/job.py). Each run is one call of scripts/train_router.py, which stores
it in the checkpoint repo when it ends. A stored run is not started again, so the job
can be started again at any time and carries on. Every ablation is trained with seed 0
first, then with seed 1, then with seed 2. Before the runs at T = 1, the input
statistics at T = 1 are computed once (scripts/fit_feature_stats.py --unit-temperatures)
if the checkpoint repo does not hold them; if that fails, the runs at T = 1 are left
out of this job. A run that fails does not stop the job; two failures in a row do.

The tables come from the stored reports, with their exact values: every seed's mIoU,
the mean and the range over the seeds, and the mean's difference from the router of
Gate 2 against the larger of the two ranges. That is the rule of PLAN §6, used here
for the record: an ablation is "lower" or "higher" only if the difference is larger
than that range. Then, as means over the seeds: the other scores, the losses, mIoU per
range bin, IoU per class, and what each router does with its weights.

Ends with exit code 0 when every ablation run is stored (--table: always).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from router import files, runs  # noqa: E402
from scripts import gate2, hf_store, router_grid  # noqa: E402
from scripts._common import REPO, run_masked  # noqa: E402

TRAIN = Path(__file__).resolve().parent / "train_router.py"
FIT_STATS = Path(__file__).resolve().parent / "fit_feature_stats.py"
FAILURES_IN_A_ROW = 2   # the job stops after this many runs failed one after another
LABEL, WIDE = 34, 52    # widths of the first column
MAIN = "router of Gate 2"
SHORT = {MAIN: "Gate 2", "lambda_route 0 (no L_route)": "lr 0", "lambda_balance 0 (no L_bal)": "lb 0",
         "without the geometry inputs": "-geom", "without the uncertainty inputs": "-unc", "T_k = 1": "T = 1"}
now, percent, plain = router_grid.now, router_grid.percent, router_grid.plain


def launch(command: list[str]) -> int:
    """Run one script as its own process. What it prints goes where this script's output goes."""
    return subprocess.run(command, cwd=REPO).returncode


def chosen_configuration(listing: set[str], folder: Path) -> tuple[float, float] | None:
    """(lambda_route, tau) of the router fixed at Gate 2, from the stored result; None (and the reason) if it is not stored."""
    if gate2.STORED not in listing:
        print(f"STOP: the checkpoint repo holds no Gate 2 result ({gate2.STORED}), which fixes the configuration the "
              "ablations change. Run scripts/gate2.py first.")
        return None
    result = json.loads(hf_store.download("checkpoints", gate2.STORED, folder).read_text(encoding="utf-8"))
    router = result["choices"]["router"]
    return float(router["lambda_route"]), float(router["tau"])


def train(missing: list[dict], listing: set[str], folder: Path) -> None:
    """Train the runs one after another. A run counts only once its report is in the checkpoint repo."""
    left_out = set()
    unit = [run["name"] for run in missing if run["unit_temperatures"]]
    if unit and files.FEATURE_STATS_UNIT not in listing:
        print(f"\n=== ablations: the input statistics at T = 1 are not stored yet; computing them, started {now()} ===",
              flush=True)
        code = launch([sys.executable, str(FIT_STATS), "--unit-temperatures"])
        if code == 0 and files.FEATURE_STATS_UNIT in router_grid.stored():
            print(f"=== ablations: the input statistics at T = 1 are stored as {files.FEATURE_STATS_UNIT} ===", flush=True)
        else:
            left_out = set(unit)
            print(f"=== ablations: the input statistics at T = 1 FAILED (exit code {code}); the {len(unit)} runs at "
                  "T = 1 are left out of this job; what it printed is above ===", flush=True)
    todo = [run for run in missing if run["name"] not in left_out]
    failures, minutes = 0, []
    for index, run in enumerate(todo, start=1):
        print(f"\n=== ablations: run {index} of {len(todo)}, {run['name']} ({run['ablation']}, seed {run['seed']}), "
              f"started {now()} ===", flush=True)
        started = time.time()
        code = launch([sys.executable, str(TRAIN), *run["arguments"]])
        spent = (time.time() - started) / 60
        report = router_grid.fetch([run["name"]], router_grid.stored(), folder).get(run["name"])
        if code == 0 and report is not None:
            failures = 0
            minutes.append(spent)
            left = len(todo) - index
            ahead = (f"{left} runs left, about {left * sum(minutes) / len(minutes) / 60:.1f} h" if left
                     else "that was the last one")
            print(f"=== ablations: {run['name']} stored after {spent:.1f} min, mIoU {100 * report['dev']['miou']:.2f}%; "
                  f"{ahead} ===", flush=True)
            continue
        failures += 1
        print(f"=== ablations: {run['name']} FAILED after {spent:.1f} min (exit code {code}, "
              f"{'in' if report is not None else 'not in'} the checkpoint repo); what it printed is above ===", flush=True)
        if failures == FAILURES_IN_A_ROW:
            print(f"=== ablations: {failures} runs in a row failed, so the job stops here. Fix the reason, then start it "
                  "again ===", flush=True)
            return


def verdict(ablation: dict, main: dict, seeds: tuple[int, ...]) -> tuple[float | None, float | None, str]:
    """(mean(ablation) - mean(main), the larger of the two ranges, what the rule of PLAN §6 says) for one key's
    entries of runs.over_seeds; the rule only once both have every seed."""
    if set(ablation["values"]) != set(seeds) or set(main["values"]) != set(seeds):
        return None, None, "not every seed yet"
    if ablation["mean"] is None or main["mean"] is None:
        return None, None, "n/a"
    lower, higher = runs.decision(main, ablation), runs.decision(ablation, main)
    text = "lower" if lower["holds"] else "higher" if higher["holds"] else "within the ranges"
    if all(ablation["values"][seed] == main["values"][seed] for seed in seeds):
        text += "; the same in every seed"
    return higher["difference"], higher["largest_range"], text


def show(listing: set[str], chosen: tuple[float, float], seeds: tuple[int, ...], folder: Path) -> bool:
    """Print the tables of the stored runs. Returns True if every ablation run is stored."""
    lambda_route, tau = chosen
    plan = runs.ablations(lambda_route, tau, seeds)
    taus = sorted({*runs.TAU, *runs.TAU_SWEEP, tau})
    sweep = {value: [runs.run_name(lambda_route, value, seed) for seed in seeds] for value in taus}
    names = {run["name"] for run in plan} | {name for group in sweep.values() for name in group}
    reports = router_grid.fetch(sorted(names), listing, folder)
    stored_runs = sum(run["name"] in reports for run in plan)
    print(f"\n=== the RQ2 ablations on router_dev (PLAN section 10): {stored_runs} of {len(plan)} runs are in the checkpoint "
          f"repo; each changes one thing in the {MAIN} (lambda_route {lambda_route:g}, tau {tau:g}) ===")
    groups = {MAIN: {seed: reports[name] for seed, name in zip(seeds, sweep[tau]) if name in reports}}
    for run in plan:
        found = reports.get(run["name"])
        groups.setdefault(run["ablation"], {})
        if found is not None:
            groups[run["ablation"]][run["seed"]] = found
    if not groups[MAIN]:
        print(f"the {MAIN} is not in the checkpoint repo (router/runs/{sweep[tau][0]}/ ...), so nothing is compared")
        return False
    summaries = {label: runs.over_seeds(found) for label, found in groups.items() if found}
    main = summaries[MAIN]
    first = next(iter(groups[MAIN].values()))
    far = f"{first['dev']['far']['from_m']:g} m"

    print("mIoU over the 19 classes (%): every seed, the mean and the range over the seeds; then the mean minus that of")
    print(f"the {MAIN}, the larger of the two ranges, and what the rule of PLAN section 6 says (for the record).")
    print(f"  {'':<{LABEL}}|" + "".join(f"{f'seed {seed}':>8}" for seed in seeds) + f" |{'mean':>8}{'range':>8} |"
          f"{'diff':>8}{'larger':>8} |")

    def cells(miou: dict) -> str:
        return "".join(percent(miou["values"][seed]) if seed in miou["values"] else f"{'-':>8}" for seed in seeds)

    for label in groups:
        if label not in summaries:
            print(f"  {label:<{LABEL}}| not in the checkpoint repo yet")
            continue
        miou = summaries[label]["miou"]
        line = f"  {label:<{LABEL}}|{cells(miou)} |{percent(miou['mean'])}{percent(miou['range'])} |"
        if label != MAIN:
            difference, largest, text = verdict(miou, main["miou"], seeds)
            line += (f"{'-':>8}{'-':>8} | {text}" if difference is None
                     else f"{100 * difference:+8.2f}{percent(largest)} | {text}")
        if len(miou["values"]) != len(seeds):
            line += f"   ({len(miou['values'])} of {len(seeds)} seeds)"
        print(line)

    print(f"\nmeans over the seeds: mIoU over the 17 router-side classes, mIoU at {far} and more, point accuracy, ECE (all in %),")
    print("NLL, training minutes; L_route in the last epoch (unweighted, so also shown where it was not trained);")
    print("the largest L_bal of any epoch and seed; the mean weight on the first expert")
    one = first.get("routing", {}).get("experts", ["spunet"])[0]
    print(f"  {'':<{LABEL}}|{'mIoU-17':>8}{far + '+':>8}{'acc':>8}{'ECE':>8}{'NLL':>8}{'min':>8}{'L_route':>9}{'L_bal':>8}"
          f"{'w ' + one:>10}")
    for label, summary in summaries.items():
        def mean(key: str):
            return summary[key]["mean"] if key in summary else None
        balance = summary.get("balance_max")
        print(f"  {label:<{LABEL}}|{percent(mean('miou_seen'))}{percent(mean('far'))}{percent(mean('accuracy'))}"
              f"{percent(mean('ece'))}{plain(mean('nll'), digits=4)}{plain(mean('train_minutes'), digits=1)}"
              f"{plain(mean('last/route'), 9, 4)}{plain(None if balance is None else max(balance['values'].values()), 8, 4)}"
              f"{plain(mean(f'weight/{one}'), 10, 3)}")

    print(f"\nthe tau sweep at lambda_route {lambda_route:g} (tau {', '.join(f'{t:g}' for t in runs.TAU)} from the grid): "
          "mean and range of the mIoU (%) over the seeds")
    for value in taus:
        found = {seed: reports[name] for seed, name in zip(seeds, sweep[value]) if name in reports}
        if not found:
            print(f"  tau {value:<6g} not in the checkpoint repo yet")
            continue
        miou = runs.over_seeds(found)["miou"]
        print(f"  tau {value:<6g}{percent(miou['mean'])}{percent(miou['range'])}"
              + ("" if len(found) == len(seeds) else f"   ({len(found)} of {len(seeds)} seeds)")
              + (f"   <- the {MAIN}" if value == tau else ""))

    columns = [label for label in SHORT if label in summaries]
    head = "".join(f"{SHORT[label]:>10}" for label in columns)

    def table(rows: list[tuple], width: int) -> None:
        print(f"  {'':<{width}}{head}")
        for row_label, key, cell in rows:
            print(f"  {row_label:<{width}}" + "".join(
                cell(summaries[label][key]["mean"] if key in summaries[label] else None) for label in columns))

    def share(value):
        return percent(value, 10, 1)

    def weight(value):
        return plain(value, 10, 3)

    bins = [f"{b['from_m']:g}" + ("+" if b["to_m"] is None else f"-{b['to_m']:g}") + " m" for b in first["dev"]["range_bins"]]
    legend = ", ".join(f"{SHORT[label]} = {label}" for label in columns)
    print(f"\nmIoU per range bin and IoU per class (%), mean over the seeds; columns: {legend}")
    table([*[(label, f"bin/{i}", share) for i, label in enumerate(bins)], (f"{far} and more", "far", share),
           *[(name, f"iou/{name}", share) for name in first["dev"]["iou"]]], LABEL)
    routing = first.get("routing")
    if routing:
        one, two = routing["experts"]
        rows = [(f"mean weight on {one}, all points", f"weight/{one}", weight),
                *[(f"mean weight on {one}, {label}", f"weight_bin/{i}/{one}", weight) for i, label in enumerate(bins)]]
        for outcome in (f"only_{one}_right", f"only_{two}_right"):
            shown = two if outcome == f"only_{two}_right" else one
            text = outcome.replace("_", " ")
            rows += [(f"{text}: larger weight on {shown}, %", f"{outcome}/larger/{shown}", share),
                     (f"{text}: fused prediction right, %", f"{outcome}/fused_right", share)]
        print("\nwhat each router does with its weights (the two weights of a point sum to 1), mean over the seeds; "
              "columns as above")
        table(rows, WIDE)
    return stored_runs == len(plan)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true", help="only show the stored runs; train nothing")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(runs.SEEDS), help="the seeds (default: 0 1 2)")
    args = parser.parse_args()
    seeds = tuple(args.seeds)
    found = hf_store.check("checkpoints", write=not args.table)
    print(f"checkpoint repo: {found['repo']} (private)", flush=True)
    listing = router_grid.stored()
    with tempfile.TemporaryDirectory() as folder:
        chosen = chosen_configuration(listing, Path(folder))
        if chosen is None:
            return 1
        plan = runs.ablations(*chosen, seeds)
        missing = [run for run in plan if runs.report_path(run["name"]) not in listing]
        print(f"the RQ2 ablations (PLAN section 10) around the {MAIN}, lambda_route {chosen[0]:g}, tau {chosen[1]:g}: "
              f"{len(plan)} runs, {len(plan) - len(missing)} in the checkpoint repo, {len(missing)} not yet", flush=True)
        if missing and not args.table:
            train(missing, listing, Path(folder))
            listing = router_grid.stored()
        complete = show(listing, chosen, seeds, Path(folder))
    if args.table:
        return 0
    if not complete:
        still = [run["name"] for run in plan if runs.report_path(run["name"]) not in listing]
        print(f"STOP: {len(still)} ablation runs are still missing ({', '.join(still)}). Start the job again.")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
