"""Train the RQ2 ablation "per-point vs neighbourhood" and show it beside the per-point runs (docs/PLAN.md §7, §10).

    python scripts/neighbourhood.py            # the statistics once, then the missing runs one after another, then the tables
    python scripts/neighbourhood.py --table    # only the tables of the runs stored so far; trains nothing, needs no GPU

What the user decided (17 Nov and 9 Dec, PLAN §16): the router fixed at Gate 2, the
stacking variant fixed at Gate 2 (baseline 6) and baseline 7 each get 76 more inputs
per point, the mean and the largest value of each expert's q_k(c) at T_k over the
point's 15 nearest other points of the scan (router/features.py `context`). Each is
trained with seeds 0, 1, 2 exactly as its stored per-point run, with only these inputs
added: 9 runs on router_dev (router/runs.py `neighbourhood_runs`), the three methods
with seed 0 first, then seed 1, then seed 2. The router of the main result stays
per-point; this is an ablation, and the larger first layer means a gain may come from
capacity as well as from the neighbourhood (stacking gets the same inputs, which bounds
this but does not remove it).

The size control (proposed after the 9 runs and agreed by the user on 9 Dec, PLAN §16):
the per-point router of Gate 2 with both hidden layers 92 wide instead of 64, 10,030
parameters against the 10,050 of the neighbourhood router, seeds 0, 1, 2 (router/runs.py
`size_control_runs`; scripts/train_router.py --hidden 92). The job trains these 3 runs
after the 9 above. Their table compares width 92 with width 64 (the size alone) and the
neighbourhood router with width 92 (the inputs at about the same size).

Before the first run, the statistics of the 76 inputs on router_train are computed once
(scripts/fit_neighbourhood_stats.py) if the checkpoint repo does not hold them and a run
with the neighbourhood inputs is still missing; those runs need them, so if that fails
nothing is trained. Each run is one call of
scripts/train_router.py, train_stacking.py or train_amvnet.py with --neighbourhood,
which stores it in the checkpoint repo when it ends; each finds the neighbours of every
point of the training scans first (a few minutes, about 21 GB of memory). A stored run
is not started again, so the job can be started again at any time and carries on. A
run that fails does not stop the job; two failures in a row do.

The tables come from the stored reports, with their exact values: for each method its
per-point runs and its neighbourhood runs, every seed's mIoU, the mean and the range
over the seeds, and the difference of the means against the larger of the two ranges.
That is the rule of PLAN §6, used here for the record: the neighbourhood inputs make a
method "higher" or "lower" only if the difference is larger than that range. Then, as
means over the seeds: the parameters, the other scores, mIoU per range bin and IoU per
class.

Ends with exit code 0 when every run is stored (--table: always).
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
from scripts import ablations, gate2, hf_store, router_grid  # noqa: E402
from scripts._common import REPO, run_masked  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
FIT_STATS = SCRIPTS / "fit_neighbourhood_stats.py"
FAILURES_IN_A_ROW = 2   # the job stops after this many runs failed one after another
MAX_MINUTES = 60        # a run stops after its timing steps if its projected training time is above this (as for baseline 7)
LABEL = 48              # width of the first column
KINDS = {False: "per-point", True: "neighbourhood"}
now, percent, plain = router_grid.now, router_grid.percent, router_grid.plain


def launch(command: list[str]) -> int:
    """Run one script as its own process. What it prints goes where this script's output goes."""
    return subprocess.run(command, cwd=REPO).returncode


def choices(listing: set[str], folder: Path) -> tuple[float, float, str] | None:
    """(lambda_route, tau, stacking variant) fixed at Gate 2, from the stored result; None (and the reason) if it is
    not stored."""
    if gate2.STORED not in listing:
        print(f"STOP: the checkpoint repo holds no Gate 2 result ({gate2.STORED}), which fixes the router and the "
              "stacking variant this ablation changes. Run scripts/gate2.py first.")
        return None
    result = json.loads(hf_store.download("checkpoints", gate2.STORED, folder).read_text(encoding="utf-8"))
    router, stacking = result["choices"]["router"], result["choices"]["stacking"]
    return float(router["lambda_route"]), float(router["tau"]), str(stacking["method"])


def train(missing: list[dict], listing: set[str], folder: Path) -> None:
    """The statistics if needed, then the runs one after another. A run counts only once its report is in the
    checkpoint repo."""
    if files.FEATURE_STATS_CONTEXT not in listing and any("--neighbourhood" in run["arguments"] for run in missing):
        print(f"\n=== neighbourhood: the statistics of the 76 inputs are not stored yet; computing them, started {now()} ===",
              flush=True)
        code = launch([sys.executable, str(FIT_STATS)])
        if code != 0 or files.FEATURE_STATS_CONTEXT not in router_grid.stored():
            print(f"=== neighbourhood: the statistics FAILED (exit code {code}); the runs with the neighbourhood inputs "
                  "need them, so nothing is trained; what it printed is above ===", flush=True)
            return
        print(f"=== neighbourhood: the statistics are stored as {files.FEATURE_STATS_CONTEXT} ===", flush=True)
    failures, minutes = 0, []
    for index, run in enumerate(missing, start=1):
        print(f"\n=== neighbourhood: run {index} of {len(missing)}, {run['name']} ({run['label']}, seed {run['seed']}), "
              f"started {now()} ===", flush=True)
        started = time.time()
        code = launch([sys.executable, str(SCRIPTS / runs.NEIGHBOURHOOD_SCRIPTS[run["script"]]), *run["arguments"],
                       "--max-minutes", str(MAX_MINUTES)])
        spent = (time.time() - started) / 60
        report = router_grid.fetch([run["name"]], router_grid.stored(), folder).get(run["name"])
        if code == 0 and report is not None:
            failures = 0
            minutes.append(spent)
            left = len(missing) - index
            ahead = (f"{left} runs left, about {left * sum(minutes) / len(minutes) / 60:.1f} h" if left
                     else "that was the last one")
            print(f"=== neighbourhood: {run['name']} stored after {spent:.1f} min, mIoU {100 * report['dev']['miou']:.2f}%; "
                  f"{ahead} ===", flush=True)
            continue
        failures += 1
        print(f"=== neighbourhood: {run['name']} FAILED after {spent:.1f} min (exit code {code}, "
              f"{'in' if report is not None else 'not in'} the checkpoint repo); what it printed is above ===", flush=True)
        if failures == FAILURES_IN_A_ROW:
            print(f"=== neighbourhood: {failures} runs in a row failed, so the job stops here. Fix the reason, then start "
                  "it again ===", flush=True)
            return


def show(listing: set[str], chosen: tuple[float, float, str], seeds: tuple[int, ...], folder: Path) -> bool:
    """Print the tables of the stored runs. Returns True if every run of the ablation is stored."""
    plan = runs.neighbourhood_runs(*chosen, seeds)
    reports = router_grid.fetch(sorted({run["name"] for run in plan} | {run["per_point"] for run in plan}), listing, folder)
    stored_runs = sum(run["name"] in reports for run in plan)
    print(f"\n=== RQ2, per-point vs neighbourhood, on router_dev (PLAN sections 7, 10): {stored_runs} of {len(plan)} runs "
          "are in the checkpoint repo; each method of Gate 2 with the 76 neighbourhood inputs added ===")
    methods = list(dict.fromkeys(run["label"] for run in plan))
    groups: dict[tuple[str, bool], dict[int, dict]] = {}
    for run in plan:
        for neighbourhood, name in ((False, run["per_point"]), (True, run["name"])):
            groups.setdefault((run["label"], neighbourhood), {})
            if name in reports:
                groups[(run["label"], neighbourhood)][run["seed"]] = reports[name]
    summaries = {key: runs.over_seeds(found) for key, found in groups.items() if found}

    print("mIoU over the 19 classes (%): every seed, the mean and the range over the seeds; on the neighbourhood row, its")
    print("mean minus that of the per-point runs, the larger of the two ranges, and what the rule of PLAN section 6 says")
    print("(for the record).")
    print(f"  {'':<{LABEL}}|" + "".join(f"{f'seed {seed}':>8}" for seed in seeds) + f" |{'mean':>8}{'range':>8} |"
          f"{'diff':>8}{'larger':>8} |")
    for label in methods:
        for neighbourhood in (False, True):
            name = f"{label}, {KINDS[neighbourhood]}"
            summary = summaries.get((label, neighbourhood))
            if summary is None:
                print(f"  {name:<{LABEL}}| not in the checkpoint repo yet")
                continue
            miou = summary["miou"]
            cells = "".join(percent(miou["values"][seed]) if seed in miou["values"] else f"{'-':>8}" for seed in seeds)
            line = f"  {name:<{LABEL}}|{cells} |{percent(miou['mean'])}{percent(miou['range'])} |"
            base = summaries.get((label, False))
            if neighbourhood:
                if base is None:
                    line += f"{'-':>8}{'-':>8} | no per-point runs to compare with"
                else:
                    difference, largest, text = ablations.verdict(miou, base["miou"], seeds)
                    line += (f"{'-':>8}{'-':>8} | {text}" if difference is None
                             else f"{100 * difference:+8.2f}{percent(largest)} | {text}")
            if len(miou["values"]) != len(seeds):
                line += f"   ({len(miou['values'])} of {len(seeds)} seeds)"
            print(line)

    keys = [key for key in ((label, n) for label in methods for n in (False, True)) if key in summaries]
    if not keys:
        return False
    first = next(iter(groups[keys[0]].values()))
    far = f"{first['dev']['far']['from_m']:g} m"
    print(f"\nmeans over the seeds: parameters, mIoU over the 17 router-side classes, mIoU at {far} and more, point accuracy,")
    print("ECE (all in %), NLL, training minutes")
    print(f"  {'':<{LABEL}}|{'params':>8}{'mIoU-17':>8}{far + '+':>8}{'acc':>8}{'ECE':>8}{'NLL':>8}{'min':>8}")
    for key in keys:
        summary = summaries[key]
        parameters = {report["parameters"] for report in groups[key].values()}
        shown = f"{parameters.pop():>8,}" if len(parameters) == 1 else f"{'differ':>8}"
        print(f"  {key[0] + ', ' + KINDS[key[1]]:<{LABEL}}|{shown}{percent(summary['miou_seen']['mean'])}"
              f"{percent(summary['far']['mean'])}{percent(summary['accuracy']['mean'])}{percent(summary['ece']['mean'])}"
              f"{plain(summary['nll']['mean'], digits=4)}{plain(summary['train_minutes']['mean'], digits=1)}")

    short = {key: f"{'R' if key[0].startswith('router') else '7' if key[0].startswith('amvnet') else 'S'}"
                  f"{'+nb' if key[1] else ''}" for key in keys}
    legend = ", ".join(f"{short[key]} = {key[0]}, {KINDS[key[1]]}" for key in keys)
    bins = [f"{b['from_m']:g}" + ("+" if b["to_m"] is None else f"-{b['to_m']:g}") + " m" for b in first["dev"]["range_bins"]]
    rows = [*[(label, f"bin/{i}") for i, label in enumerate(bins)], (f"{far} and more", "far"),
            *[(name, f"iou/{name}") for name in first["dev"]["iou"]]]
    print(f"\nmIoU per range bin and IoU per class (%), mean over the seeds; columns: {legend}")
    print(f"  {'':<{LABEL - 16}}" + "".join(f"{short[key]:>8}" for key in keys))
    for row_label, metric in rows:
        print(f"  {row_label:<{LABEL - 16}}" + "".join(
            percent(summaries[key][metric]["mean"] if metric in summaries[key] else None) for key in keys))
    return stored_runs == len(plan)


def show_control(listing: set[str], chosen: tuple[float, float, str], seeds: tuple[int, ...], folder: Path) -> bool:
    """Print the size control beside the router's per-point and neighbourhood runs. Returns True if every run of the
    size control is stored."""
    control = runs.size_control_runs(chosen[0], chosen[1], seeds)
    names = {"plain": {run["seed"]: run["per_point"] for run in control},
             "wide": {run["seed"]: run["name"] for run in control},
             "neighbourhood": {run["seed"]: run["neighbourhood"] for run in control}}
    reports = router_grid.fetch(sorted({name for group in names.values() for name in group.values()}), listing, folder)
    stored_runs = sum(run["name"] in reports for run in control)
    wide = runs.SIZE_CONTROL_HIDDEN
    print(f"\n=== RQ2, size control, on router_dev: {stored_runs} of {len(control)} runs are in the checkpoint repo; the "
          f"per-point router (lambda_route {chosen[0]:g}, tau {chosen[1]:g}) with both hidden layers {wide} wide, about "
          "the size of the neighbourhood router ===")
    rows = {"plain": f"per-point, width {runs.HIDDEN} (Gate 2)", "wide": f"per-point, width {wide}",
            "neighbourhood": f"neighbourhood, width {runs.HIDDEN}"}
    groups = {key: {seed: reports[name] for seed, name in names[key].items() if name in reports} for key in rows}
    summaries = {key: runs.over_seeds(found) for key, found in groups.items() if found}
    print("mIoU over the 19 classes (%): every seed, the mean and the range over the seeds")
    print(f"  {'':<{LABEL}}|" + "".join(f"{f'seed {seed}':>8}" for seed in seeds) + f" |{'mean':>8}{'range':>8} |")
    for key, label in rows.items():
        summary = summaries.get(key)
        if summary is None:
            print(f"  {label:<{LABEL}}| not in the checkpoint repo yet")
            continue
        miou = summary["miou"]
        cells = "".join(percent(miou["values"][seed]) if seed in miou["values"] else f"{'-':>8}" for seed in seeds)
        print(f"  {label:<{LABEL}}|{cells} |{percent(miou['mean'])}{percent(miou['range'])} |"
              + (f"   ({len(miou['values'])} of {len(seeds)} seeds)" if len(miou["values"]) != len(seeds) else ""))
    print("the difference of the means against the larger of the two ranges, and what the rule of PLAN section 6 says")
    print("(for the record):")
    print(f"  {'':<{LABEL}}|{'diff':>8}{'larger':>8} |")
    for key, base, label in (("wide", "plain", f"width {wide} minus width {runs.HIDDEN} (size alone)"),
                             ("neighbourhood", "wide", f"neighbourhood minus width {wide} (same size)")):
        if key not in summaries or base not in summaries:
            print(f"  {label:<{LABEL}}|{'-':>8}{'-':>8} | not both in the checkpoint repo yet")
            continue
        difference, largest, text = ablations.verdict(summaries[key]["miou"], summaries[base]["miou"], seeds)
        print(f"  {label:<{LABEL}}|" + (f"{'-':>8}{'-':>8}" if difference is None
                                         else f"{100 * difference:+8.2f}{percent(largest)}") + f" | {text}")
    keys = [key for key in rows if key in summaries]
    if not keys:
        return False
    first = next(iter(groups[keys[0]].values()))
    far = f"{first['dev']['far']['from_m']:g} m"
    print(f"\nmeans over the seeds: parameters, mIoU over the 17 router-side classes, mIoU at {far} and more, point accuracy,")
    print("ECE (all in %), NLL, training minutes")
    print(f"  {'':<{LABEL}}|{'params':>8}{'mIoU-17':>8}{far + '+':>8}{'acc':>8}{'ECE':>8}{'NLL':>8}{'min':>8}")
    for key in keys:
        summary = summaries[key]
        parameters = {report["parameters"] for report in groups[key].values()}
        shown = f"{parameters.pop():>8,}" if len(parameters) == 1 else f"{'differ':>8}"
        print(f"  {rows[key]:<{LABEL}}|{shown}{percent(summary['miou_seen']['mean'])}{percent(summary['far']['mean'])}"
              f"{percent(summary['accuracy']['mean'])}{percent(summary['ece']['mean'])}"
              f"{plain(summary['nll']['mean'], digits=4)}{plain(summary['train_minutes']['mean'], digits=1)}")
    short = {"plain": f"R{runs.HIDDEN}", "wide": f"R{wide}", "neighbourhood": "R+nb"}
    bins = [f"{b['from_m']:g}" + ("+" if b["to_m"] is None else f"-{b['to_m']:g}") + " m" for b in first["dev"]["range_bins"]]
    metrics = [*[(label, f"bin/{i}") for i, label in enumerate(bins)], (f"{far} and more", "far"),
               *[(name, f"iou/{name}") for name in first["dev"]["iou"]]]
    print("\nmIoU per range bin and IoU per class (%), mean over the seeds; columns: "
          + ", ".join(f"{short[key]} = {rows[key]}" for key in keys))
    print(f"  {'':<{LABEL - 16}}" + "".join(f"{short[key]:>8}" for key in keys))
    for row_label, metric in metrics:
        print(f"  {row_label:<{LABEL - 16}}" + "".join(
            percent(summaries[key][metric]["mean"] if metric in summaries[key] else None) for key in keys))
    return stored_runs == len(control)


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
        chosen = choices(listing, Path(folder))
        if chosen is None:
            return 1
        plan = runs.neighbourhood_runs(*chosen, seeds)
        control = runs.size_control_runs(chosen[0], chosen[1], seeds)
        missing = [run for run in plan if runs.report_path(run["name"]) not in listing]
        missing_control = [run for run in control if runs.report_path(run["name"]) not in listing]
        print(f"RQ2, per-point vs neighbourhood (PLAN section 10), around Gate 2 (router lambda_route {chosen[0]:g}, "
              f"tau {chosen[1]:g}; {chosen[2]}): {len(plan)} runs, {len(plan) - len(missing)} in the checkpoint repo, "
              f"{len(missing)} not yet", flush=True)
        print(f"its size control (the per-point router, width {runs.SIZE_CONTROL_HIDDEN}): {len(control)} runs, "
              f"{len(control) - len(missing_control)} in the checkpoint repo, {len(missing_control)} not yet", flush=True)
        if (missing or missing_control) and not args.table:
            train(missing + missing_control, listing, Path(folder))
            listing = router_grid.stored()
        complete = show(listing, chosen, seeds, Path(folder))
        controlled = show_control(listing, chosen, seeds, Path(folder))
    if args.table:
        return 0
    complete = complete and controlled
    if not complete:
        still = [run["name"] for run in plan + control if runs.report_path(run["name"]) not in listing]
        print(f"STOP: {len(still)} runs are still missing ({', '.join(still)}). Start the job again.")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
