"""Gate 2 (docs/PLAN.md §6) on router_dev: the three choices, both rules, the block bootstrap and gap closed.

    python scripts/gate2.py              # prints the summary and stores it as router/gate2.json in the checkpoint repo
    python scripts/gate2.py --no-store   # prints it and writes results/router/gate2.json only

Reads only what is stored in the private checkpoint repo, so it needs no GPU and no
data: the reports of the 18 runs of the router grid and of the learned baselines (6,
6b and 7, seeds 0, 1, 2), the results without training of baselines 1 to 5
(scripts/eval_fusion.py --store, at T = 1 and at T_k), and the per-frame confusion
matrices of the methods that are compared.

1. The three choices that Gate 2 fixes, each by the rule the plan gives for it: the
   router configuration with the highest mean router_dev mIoU over the seeds (§7); the
   stacking variant, the one of baselines 6 and 6b with the higher mean (§6); the best
   baseline, the one of baselines 1 to 7 with the highest mean (§6, second comparison).
2. Both rules of §6 for that configuration: mean(router) - mean(other) >
   max(range(router), range(other)); a method without seeds has range 0.
3. The block bootstrap of §9, for router - stacking and router - best baseline:
   resamples of blocks of consecutive scans (numbers in configs/metrics.yaml), a 95%
   interval. A method's mIoU in a resample is the mean over its seeds, each seed scored
   on the same blocks (eval/metrics.py). A secondary result: the rules decide.
4. Gap closed (§9) of every method: (mIoU - best single expert) / (oracle - best single
   expert), with the oracle of the experts' outputs as stored (T = 1) for every method.

Before any of it the per-frame matrices are checked: one per scan of router_dev for
every method, the same true-class counts per scan in all of them (the same scans in the
same order), and the sum over the scans gives the mIoU of the method's stored report.

Gate 2 is fixed once. A stored router/gate2.json with the same content is reported, not
replaced; one with other content (a stored run changed since) is refused without --force.
Exit code 0 when the summary was made, whatever the rules say; 1 when something is
missing or does not fit together.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import splits  # noqa: E402
from router import runs  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

DEV_ROLE = "router_dev"
STORED = "router/gate2.json"              # in the checkpoint repo; also written to results/router/gate2.json
RUN_CONFUSIONS = "dev_frame_confusions.npy"
FUSION_CONFUSIONS = "frame_confusions.npz"
BOOTSTRAP_SEED = 0
ORACLE_VARIANT = "as-stored"              # gap closed: the oracle of the stored outputs (T = 1) for every method
EXPERTS = ("spunet", "cenet")
TOLERANCE = 1e-12                         # a stored mIoU and the one of the per-frame matrices must agree to this


class Unfit(Exception):
    """Something Gate 2 needs is not in the checkpoint repo, or the stored files do not fit together."""


def dev_frames() -> tuple[str, ...]:
    return splits.frames(DEV_ROLE)


class Store:
    """The files of the checkpoint repo, downloaded into one folder when they are first asked for."""

    def __init__(self, folder: Path):
        self.folder, self.listing = folder, set(hf_store.listing("checkpoints"))

    def path(self, name: str) -> Path:
        if name not in self.listing:
            raise Unfit(f"{name} is not in the checkpoint repo")
        return hf_store.download("checkpoints", name, self.folder)

    def json(self, name: str) -> dict:
        return json.loads(self.path(name).read_text(encoding="utf-8"))


def learned_name(method: str, seed: int) -> str:
    return f"{method}-seed{seed}"


def collect(store: Store, frames: int) -> tuple[dict, dict]:
    """The reports of every run and both stored fusion results. Refuses if any is missing or is a sample."""
    names = [run["name"] for run in runs.grid()] + [learned_name(m, s) for m in runs.LEARNED for s in runs.SEEDS]
    needed = [runs.report_path(name) for name in names] + [runs.fusion_report_path(v, DEV_ROLE) for v in runs.FUSION_VARIANTS]
    missing = [name for name in needed if name not in store.listing]
    if missing:
        raise Unfit(f"{len(missing)} reports are not in the checkpoint repo: {', '.join(missing)}")
    reports = {name: store.json(runs.report_path(name)) for name in names}
    fused = {variant: store.json(runs.fusion_report_path(variant, DEV_ROLE)) for variant in runs.FUSION_VARIANTS}
    for name, report in reports.items():
        if report.get("sample_only") is not False or report.get("dev_frames") != frames:
            raise Unfit(f"{name}: not a run scored on all {frames} scans of {DEV_ROLE}")
    for variant, report in fused.items():
        if report.get("sample_only") is not False or report.get("frames") != frames or report.get("role") != DEV_ROLE:
            raise Unfit(f"the stored fusion result {variant}: not a result on all {frames} scans of {DEV_ROLE}")
    return reports, fused


class Frames:
    """Loads per-frame confusion matrices and checks that they fit the split and one another."""

    def __init__(self, store: Store, frames: int):
        self.store, self.frames, self.truth, self.checked = store, frames, None, []

    def check(self, stack: np.ndarray, stored_miou: float, label: str) -> np.ndarray:
        classes = metrics.load_config()["num_classes"]
        if stack.shape != (self.frames, classes, classes):
            raise Unfit(f"{label}: per-frame matrices of shape {stack.shape}, expected ({self.frames}, {classes}, {classes})")
        truth = stack.sum(axis=2)                       # the labelled points of every class in every scan
        if self.truth is None:
            self.truth = truth
        elif not np.array_equal(truth, self.truth):
            raise Unfit(f"{label}: the true-class counts per scan differ from those of {self.checked[0]}, "
                        "so the scans are not the same or not in the same order")
        found = metrics.miou(stack.sum(axis=0))
        if abs(found - stored_miou) > TOLERANCE:
            raise Unfit(f"{label}: the per-frame matrices give mIoU {found!r}, its stored report {stored_miou!r}")
        self.checked.append(label)
        return stack

    def run(self, name: str, report: dict) -> np.ndarray:
        stack = np.load(self.store.path(f"{runs.FOLDER}/{name}/{RUN_CONFUSIONS}"))
        return self.check(stack, report["dev"]["miou"], name)

    def fixed(self, variant: str, method: str, report: dict, groups: np.ndarray) -> np.ndarray:
        with np.load(self.store.path(f"{runs.FUSION_FOLDER}/{DEV_ROLE}-{variant}/{FUSION_CONFUSIONS}")) as stored:
            if not np.array_equal(stored["groups"], groups):
                raise Unfit(f"the stored fusion result {variant}: its scans are not those of {DEV_ROLE} in split order")
            stack = stored[method]
        return self.check(stack, report["methods"][method]["miou"], f"{method} ({variant})")


def pct(value: float) -> str:
    return f"{100 * value:.2f}"


def signed(value: float) -> str:
    return f"{100 * value:+.2f}"


def summarise(store: Store) -> tuple[dict, list[str]]:
    """Everything Gate 2 states, as JSON values, and the lines that print it."""
    names = dev_frames()
    groups = np.array([splits.parse_frame_id(name)[0] for name in names])
    reports, fused = collect(store, len(names))
    lines = []
    say = lines.append

    configurations = {(lr, tau): runs.over_seeds({s: reports[runs.run_name(lr, tau, s)] for s in runs.SEEDS})
                      for lr in runs.LAMBDA_ROUTE for tau in runs.TAU}
    learned = {m: runs.over_seeds({s: reports[learned_name(m, s)] for s in runs.SEEDS}) for m in runs.LEARNED}
    candidates = runs.fixed_candidates(fused)
    for method, summary in learned.items():
        candidates[f"{method} ({runs.LEARNED[method]})"] = {**summary, "source": {"learned": method}}
    if set(candidates) != set(runs.EXPECTED):
        raise Unfit(f"the candidates of the second comparison are not those of PLAN section 6: "
                    f"missing {sorted(set(runs.EXPECTED) - set(candidates))}, more {sorted(set(candidates) - set(runs.EXPECTED))}")

    # 1. the three choices
    chosen = runs.best(configurations)
    router = configurations[chosen]["miou"]
    stacking = runs.best({method: learned[method] for method in runs.STACKING})
    best_label = max(candidates, key=lambda label: candidates[label]["miou"]["mean"])
    best = candidates[best_label]["miou"]

    # 2. both rules
    primary = runs.decision(router, learned[stacking]["miou"])
    second = runs.decision(router, best)

    # 3. the block bootstrap, on the checked per-frame matrices. The first ones read are those of the best single
    # expert in the stored fusion result, which records the sequence of every scan: every later set must have the
    # same true-class counts per scan, so all are in that scan order.
    loader = Frames(store, len(names))
    loader.fixed(ORACLE_VARIANT, EXPERTS[0], fused[ORACLE_VARIANT], groups)
    router_stack = np.stack([loader.run(runs.run_name(*chosen, s), reports[runs.run_name(*chosen, s)]) for s in runs.SEEDS])
    stacking_stack = np.stack([loader.run(learned_name(stacking, s), reports[learned_name(stacking, s)]) for s in runs.SEEDS])
    source = candidates[best_label]["source"]
    if "learned" in source:
        best_stack = (stacking_stack if source["learned"] == stacking else
                      np.stack([loader.run(learned_name(source["learned"], s), reports[learned_name(source["learned"], s)])
                                for s in runs.SEEDS]))
    else:
        best_stack = loader.fixed(source["variant"], source["method"], fused[source["variant"]], groups)[None]
    settings = metrics.load_config()["bootstrap"]
    bootstrap = {}
    for key, other, rule in (("router_minus_stacking", stacking_stack, primary), ("router_minus_best_baseline", best_stack, second)):
        result = metrics.block_bootstrap_difference(router_stack, other, groups, block_frames=settings["block_frames"],
                                                    resamples=settings["resamples"], seed=BOOTSTRAP_SEED)
        if abs(result["difference"] - rule["difference"]) > TOLERANCE:
            raise Unfit(f"{key}: the bootstrap's difference on all scans ({result['difference']!r}) is not the rule's "
                        f"({rule['difference']!r})")
        bootstrap[key] = result

    # 4. gap closed, against one oracle for every method
    as_stored = fused[ORACLE_VARIANT]["methods"]
    best_single = max(EXPERTS, key=lambda expert: as_stored[expert]["miou"])
    single, oracle = as_stored[best_single]["miou"], as_stored["oracle"]["miou"]
    methods = {f"router, lambda_route {lr:g}, tau {tau:g}": summary["miou"] for (lr, tau), summary in configurations.items()}
    methods.update({label: entry["miou"] for label, entry in candidates.items()})
    gap = {label: metrics.gap_closed(miou["mean"], single, oracle) for label, miou in methods.items()}

    result = {
        "split": DEV_ROLE, "frames": len(names), "points": reports[runs.run_name(*chosen, 0)]["dev"]["points"],
        "seeds": list(runs.SEEDS),
        "choices": {
            "router": {"lambda_route": chosen[0], "tau": chosen[1], "runs": [runs.run_name(*chosen, s) for s in runs.SEEDS],
                       "miou": router},
            "stacking": {"method": stacking, "baseline": runs.STACKING[stacking],
                         "runs": [learned_name(stacking, s) for s in runs.SEEDS], "miou": learned[stacking]["miou"]},
            "best_baseline": {"label": best_label, "source": source, "miou": best}},
        "primary_rule": primary, "second_comparison": second,
        "configurations": [{"lambda_route": lr, "tau": tau, "miou": summary["miou"],
                            "against_stacking": runs.decision(summary["miou"], learned[stacking]["miou"]),
                            "against_best_baseline": runs.decision(summary["miou"], best)}
                           for (lr, tau), summary in configurations.items()],
        "candidates": {label: entry["miou"] for label, entry in candidates.items()},
        "bootstrap": bootstrap,
        "gap_closed": {"best_single": best_single, "best_single_miou": single, "oracle_miou": oracle,
                       "oracle_from": ORACLE_VARIANT, "methods": gap},
        "checked": loader.checked,
        "inputs": {**{name: report.get("recipe_sha256") for name, report in sorted(reports.items())},
                   **{f"fusion {variant}": report.get("recipe_sha256") for variant, report in fused.items()}},
    }

    # what is printed
    say(f"\n=== Gate 2 on {DEV_ROLE} (PLAN section 6): {len(names)} scans, {result['points']:,} scored points ===")
    say(f"checked: {len(loader.checked)} sets of per-frame confusion matrices ({', '.join(loader.checked)}): one per scan, "
        "the same true-class counts per scan in all of them, and each gives the mIoU of its stored report")
    say("the three choices, each by its rule (mIoU in %, seeds 0, 1, 2):")
    values = ", ".join(pct(router["values"][s]) for s in runs.SEEDS)
    say(f"  router configuration, the highest mean of the 6 (section 7): lambda_route {chosen[0]:g}, tau {chosen[1]:g}: "
        f"{values}; mean {pct(router['mean'])}, range {pct(router['range'])}")
    other = next(method for method in runs.STACKING if method != stacking)
    say(f"  stacking variant, the higher mean of baselines 6 and 6b (section 6): {stacking} ({runs.STACKING[stacking]}), "
        f"mean {pct(learned[stacking]['miou']['mean'])}, range {pct(learned[stacking]['miou']['range'])} "
        f"({runs.STACKING[other]}: mean {pct(learned[other]['miou']['mean'])}, range {pct(learned[other]['miou']['range'])})")
    say(f"  best baseline, the highest mean of baselines 1 to 7 (section 6, second comparison): {best_label}, "
        f"mean {pct(best['mean'])}, range {pct(best['range'])}")
    for title, rule in (("primary rule, router - stacking", primary), ("second comparison, router - best baseline", second)):
        say(f"{title}: {signed(rule['difference'])} points; the larger of the two ranges {pct(rule['largest_range'])}; "
            + ("HOLDS" if rule["holds"] else "does NOT hold"))
    first = bootstrap["router_minus_stacking"]
    say(f"block bootstrap (section 9; secondary, the rules decide): {first['resamples']} resamples of {first['blocks']} blocks "
        f"of consecutive scans (sizes {', '.join(map(str, first['frames_per_block']))}), seed {first['seed']}; "
        "the mean over a method's seeds in every resample")
    for key, title in (("router_minus_stacking", "router - stacking"), ("router_minus_best_baseline", "router - best baseline")):
        b = bootstrap[key]
        say(f"  {title}: {signed(b['difference'])} points, 95% interval [{signed(b['ci95'][0])}, {signed(b['ci95'][1])}]; "
            f"the router ahead in {100 * b['share_above_zero']:.1f}% of the resamples")
    say(f"gap closed (section 9) = (mIoU - best single expert) / (oracle - best single expert); best single expert "
        f"{best_single} {pct(single)}%, oracle of the stored outputs (T = 1) {pct(oracle)}%")
    say(f"  {'mIoU':>7} {'range':>6} {'gap':>8}  method (mean and range over the seeds; range 0 without seeds)")
    for label in sorted(methods, key=lambda key: -methods[key]["mean"]):
        say(f"  {pct(methods[label]['mean']):>7} {pct(methods[label]['range']):>6} {gap[label]:+8.3f}  {label}")
    say("every configuration against both (for the record; Gate 2 uses the chosen one):")
    for row in result["configurations"]:
        a, b = row["against_stacking"], row["against_best_baseline"]
        say(f"  lambda_route {row['lambda_route']:g}, tau {row['tau']:g}: mean {pct(row['miou']['mean'])}, range "
            f"{pct(row['miou']['range'])} | stacking {signed(a['difference'])} ({'holds' if a['holds'] else 'does not hold'}) | "
            f"best baseline {signed(b['difference'])} ({'holds' if b['holds'] else 'does not hold'})")
    if primary["holds"]:
        say("Gate 2: the primary rule HOLDS on router_dev. The choices above are fixed; final_eval is scored once, later (section 11).")
    else:
        say("Gate 2: the primary rule does NOT hold on router_dev. By section 6 the report becomes an honest negative result "
            "with full ablations, and final_eval still runs once for all methods.")
    return result, lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-store", action="store_true", help="do not store the result in the checkpoint repo")
    parser.add_argument("--force", action="store_true", help="replace a stored Gate 2 result whose content differs")
    args = parser.parse_args()
    found = hf_store.check("checkpoints", write=not args.no_store)
    print(f"checkpoint repo: {found['repo']} (private{'' if args.no_store else ', writable'})", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder))
        try:
            result, lines = summarise(store)
        except Unfit as problem:
            print(f"STOP: {problem}")
            return 1
        print("\n".join(lines))
        content = json.loads(json.dumps(result))      # as it reads back from the file
        previous = store.json(STORED) if STORED in store.listing else None
    path = results_dir("router") / "gate2.json"
    write_json(path, {**content, "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")})
    print(f"written: {path}")
    if args.no_store:
        print("not stored (--no-store)")
        return 0
    if previous is not None:
        finished = previous.get("finished_utc")
        previous = {key: value for key, value in previous.items() if key != "finished_utc"}
        if previous == content:
            print(f"(the checkpoint repo already holds this Gate 2 result as {STORED}, made {finished}; nothing was replaced)")
            return 0
        changed = sorted(key for key in content if previous.get(key) != content[key])
        if not args.force:
            print(f"STOP: the checkpoint repo holds another Gate 2 result as {STORED} (different: {changed}). Gate 2 is "
                  "fixed once; give --force only after agreeing in the chat, and log it in PLAN section 16.")
            return 1
        print(f"the checkpoint repo holds another Gate 2 result (different: {changed}); it is replaced (--force)")
    hf_store.upload("checkpoints", {STORED: path})
    print(f"stored in the checkpoint repo as {STORED}")
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
