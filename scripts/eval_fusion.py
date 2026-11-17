"""Fusion of the two experts with fixed weights, on a router-side split (docs/PLAN.md §6 Gate 1, §8, §9).

    python scripts/eval_fusion.py --role router_dev
    python scripts/eval_fusion.py --role router_dev --temperatures results/router/temperatures.json
    python scripts/eval_fusion.py --role router_dev --temperatures results/router/temperatures.json \
                                  --weights results/router/weights.json --store

Scores, from the experts' stored outputs and with the code in eval/metrics.py:

    each expert alone              baseline 1 (the same numbers as scripts/eval_expert.py)
    mean of probabilities          baseline 2
    mean of log-probabilities      baseline 3
    class-wise weights             baseline 4, only with --weights
    global weights                 baseline 5, only with --weights
    oracle                         per point, the expert that gives the true class more probability (PLAN §9)
    either expert right            right wherever at least one expert is right (PLAN §9)

The oracle and "either expert right" use the labels, so they are ceilings, not
methods. The script also counts where each expert is right, per range bin, and
prints the two numbers of Gate 1 that need no training: oracle minus the best
single expert, and the better average minus the best single expert.

Without --temperatures the experts' outputs are used as stored (T = 1). With it,
expert k's distribution is softmax(logp_k / T_k) everywhere, with the T_k written by
scripts/fit_temperatures.py (PLAN §7); the file must belong to the same checkpoints
as the outputs. A temperature changes no expert's most likely class, so the two
single-expert mIoU values stay the same; the averages and the oracle can change.
--weights takes the weights of baselines 4 and 5 written by scripts/fit_weights.py,
which were fitted at the temperatures, so it needs --temperatures.

Only router_train and router_dev can be scored here (PLAN §4 rule 6). Needs no GPU.
Writes results/eval/fusion_<role>.json, or fusion_<role>_temperatures.json, and the
confusion matrix of every frame and method beside it (..._frame_confusions.npz, for
the block bootstrap of PLAN §9).

--store also keeps both in the private checkpoint repo under
router/fusion/<role>-as-stored/ or router/fusion/<role>-temperatures/, so that the
exact values can be compared with the learned methods later (scripts/router_grid.py).
A result that is already stored there with the same recipe (split, checkpoints,
temperatures, weights) is reported, not computed again; another recipe under the
same name is refused unless --force is given.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from router import files, fusion  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLES = ("router_train", "router_dev")  # never final_eval
EXPERTS = dumps.EXPERTS
AVERAGES = {"mean_prob": "mean of probabilities", "mean_logprob": "mean of log-probabilities"}
WEIGHTED = {"class_weights": "class-wise weights (baseline 4)", "global_weights": "global weights (baseline 5)"}
CEILINGS = {"oracle": "oracle (ideal choice per point)", "either_right": "either expert right"}
OUTCOMES = ("both right", f"only {EXPERTS[0]} right", f"only {EXPERTS[1]} right", "both wrong")
LABELS = {**{expert: expert for expert in EXPERTS}, **AVERAGES, **WEIGHTED, **CEILINGS}
SHORT = {**{expert: expert for expert in EXPERTS}, "mean_prob": "mean-p", "mean_logprob": "mean-logp",
         "class_weights": "class-w", "global_weights": "global-w", "oracle": "oracle", "either_right": "either"}
STORE = "router/fusion"   # folder in the checkpoint repo
STORE_FILES = ("report.json", "frame_confusions.npz")


def store_name(role: str, with_temperatures: bool) -> str:
    """The folder of a stored result in the checkpoint repo."""
    return f"{STORE}/{role}-{'temperatures' if with_temperatures else 'as-stored'}"


def frame_inputs(dump_root: Path, data_root: Path, sequence: int, frame: int):
    """(train ids, xyz, [log-probabilities of every expert]) of one frame, each with one row per point."""
    scan_file = dumps.scan_path(data_root, sequence, frame)
    label_file = Path(str(scan_file).replace("velodyne", "labels")).with_suffix(".label")
    xyz = np.fromfile(scan_file, dtype="<f4").reshape(-1, 4)[:, :3]
    target = metrics.train_ids(compact.map_labels(np.fromfile(label_file, dtype="<u4")))
    logps = [dumps.read_frame(dump_root, expert, sequence, frame) for expert in EXPERTS]
    if len(target) != len(xyz) or any(len(logp) != len(xyz) for logp in logps):
        raise dumps.DumpError(f"{splits.frame_id(sequence, frame)}: {[len(logp) for logp in logps]} output rows, "
                              f"{len(xyz)} points, {len(target)} labels")
    return target, xyz, logps


def outcome_counts(preds: list[np.ndarray], target: np.ndarray, bins: np.ndarray, n_bins: int) -> np.ndarray:
    """(n_bins, 5) counts over the labelled points: the four OUTCOMES, then "the two predictions differ"."""
    labelled = target != metrics.IGNORE
    first, second = (pred[labelled] == target[labelled] for pred in preds)
    outcome = np.select([first & second, first, second], [0, 1, 2], default=3)
    differ = preds[0][labelled] != preds[1][labelled]
    table = np.zeros((n_bins, 5), dtype=np.int64)
    table[:, :4] = np.bincount(bins[labelled] * 4 + outcome, minlength=n_bins * 4).reshape(n_bins, 4)
    table[:, 4] = np.bincount(bins[labelled], weights=differ, minlength=n_bins).astype(np.int64)
    return table


def percent(value: float | None, width: int = 6) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{100 * value:{width}.1f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="score only N frames spread evenly over the role (a sample, not the split's result)")
    parser.add_argument("--temperatures", type=Path, metavar="FILE",
                        help="temperatures.json of scripts/fit_temperatures.py; without it every T is 1")
    parser.add_argument("--weights", type=Path, metavar="FILE",
                        help="weights.json of scripts/fit_weights.py: also score baselines 4 and 5 (needs --temperatures)")
    parser.add_argument("--store", action="store_true", help="keep the result in the private checkpoint repo")
    parser.add_argument("--force", action="store_true", help="with --store: replace a stored result of another recipe")
    args = parser.parse_args()
    if args.weights and not args.temperatures:
        print("STOP: --weights needs --temperatures: the weights were fitted at the experts' temperatures")
        return 1

    frames = dumps.sample_frames(args.role, args.frames_per_role)
    splits.check_not_expert(frames)
    sources = {}
    for expert in EXPERTS:
        missing = [f for f in frames if not dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f)).exists()]
        if missing:
            print(f"STOP: {len(missing)} of {len(frames)} frames of {args.role} have no {expert} output under {args.dumps}, "
                  f"e.g. {missing[0]}. Get them first (scripts/restore_dumps.py --experts {' '.join(EXPERTS)} "
                  f"--roles {args.role}).")
            return 1
        source_file = args.dumps / expert / "source.json"
        sources[expert] = json.loads(source_file.read_text(encoding="utf-8")) if source_file.exists() else {}
    temperatures, from_sample = {expert: 1.0 for expert in EXPERTS}, False
    if args.temperatures:
        temperatures, refusal = files.read_temperatures(args.temperatures, sources)
        if refusal:
            print("STOP: " + refusal)
            return 1
        from_sample = bool(json.loads(args.temperatures.read_text(encoding="utf-8")).get("sample_only"))
    scale = [temperatures[expert] for expert in EXPERTS]
    fitted, weights_sha = None, None
    if args.weights:
        fitted, refusal = files.read_weights(args.weights, sources, temperatures)
        if refusal:
            print("STOP: " + refusal)
            return 1
        from_sample = from_sample or bool(fitted.get("sample_only"))
        weights_sha = hashlib.sha256(args.weights.read_bytes()).hexdigest()
        class_weights = [fitted["class_weights"]["weights"][expert] for expert in EXPERTS]
        global_weights = [fitted["global_weights"]["weights"][expert] for expert in EXPERTS]

    sample = args.frames_per_role is not None and len(frames) < len(splits.frames(args.role))
    methods = [*EXPERTS, *AVERAGES, *(WEIGHTED if fitted else {}), *CEILINGS]
    recipe = {"role": args.role, "frames": len(frames),
              "expert_checkpoints": {expert: sources[expert].get("checkpoint_sha256") for expert in EXPERTS},
              "temperatures": temperatures, "weights_sha256": weights_sha, "methods": methods}
    recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    folder = store_name(args.role, bool(args.temperatures))
    cfg = metrics.load_config()
    if args.store:
        if sample or from_sample:
            print("STOP: --store keeps results of the whole split with fitted files only, not of a sample")
            return 1
        found = hf_store.check("checkpoints", write=True)
        print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)
        if f"{folder}/report.json" in set(hf_store.listing("checkpoints")):
            stored = json.loads(hf_store.download("checkpoints", f"{folder}/report.json", results_dir("eval") / "_repo")
                                .read_text(encoding="utf-8"))
            if stored.get("recipe_sha256") == recipe_sha:      # also with --force: there is nothing to replace
                print(f"\n(already in the checkpoint repo under {folder}/, stored {stored.get('finished_utc')}; "
                      "nothing was computed)")
                show(stored, cfg)
                return 0
            changed = sorted(key for key in recipe if stored.get("recipe", {}).get(key) != recipe[key])
            if not args.force:
                print(f"STOP: the checkpoint repo holds {folder}/ with another recipe (different: {changed}). "
                      "Give --force to replace it.")
                return 1
            print(f"the checkpoint repo holds {folder}/ with another recipe (different: {changed}); it is replaced (--force)",
                  flush=True)

    edges, n_bins = cfg["range_bins"], len(cfg["range_bins"]) - 1
    evaluators = {name: metrics.Evaluator(per_frame=True) for name in methods}
    outcomes = np.zeros((n_bins, 5), dtype=np.int64)
    started = time.time()
    for done, name in enumerate(frames, start=1):
        sequence, frame = splits.parse_frame_id(name)
        target, xyz, logps = frame_inputs(args.dumps, args.data_root, sequence, frame)
        probs = [fusion.probabilities(logp, t) for logp, t in zip(logps, scale)]
        for expert, prob in zip(EXPERTS, probs):
            evaluators[expert].add(target, xyz, prob=prob, group=sequence)
        evaluators["mean_prob"].add(target, xyz, prob=fusion.mean_of_probabilities(logps, scale), group=sequence)
        evaluators["mean_logprob"].add(target, xyz, prob=fusion.mean_of_log_probabilities(logps, scale), group=sequence)
        if fitted:
            evaluators["class_weights"].add(target, xyz, prob=fusion.class_weighted(logps, class_weights, scale), group=sequence)
            evaluators["global_weights"].add(target, xyz, prob=fusion.globally_weighted(logps, global_weights, scale),
                                             group=sequence)
        stacked = np.stack(probs)
        evaluators["oracle"].add(target, xyz, pred=metrics.oracle_prediction(stacked, target), group=sequence)
        evaluators["either_right"].add(target, xyz, pred=metrics.either_right_prediction(stacked, target), group=sequence)
        outcomes += outcome_counts([prob.argmax(axis=1) for prob in probs], target, metrics.range_bin(xyz, edges), n_bins)
        if done % 100 == 0 or done == len(frames):
            print(f"  {done}/{len(frames)} frames, {(time.time() - started) / done:.3f} s per frame", flush=True)

    results = {name: evaluator.summary() for name, evaluator in evaluators.items()}
    best = max(EXPERTS, key=lambda expert: results[expert]["miou"])
    best_miou, oracle_miou = results[best]["miou"], results["oracle"]["miou"]
    gate = {"best_single": best, "best_single_miou": best_miou, "oracle_minus_best_single": oracle_miou - best_miou,
            **{f"{name}_minus_best_single": results[name]["miou"] - best_miou for name in AVERAGES},
            **{f"{name}_gap_closed": metrics.gap_closed(results[name]["miou"], best_miou, oracle_miou)
               if oracle_miou > best_miou else None for name in AVERAGES}}
    report = {"role": args.role, "sample_only": sample, "frames": len(frames), "sources": sources,
              "temperatures": temperatures, "temperatures_file": str(args.temperatures) if args.temperatures else None,
              "temperatures_from_a_sample_fit": from_sample, "weights_file": str(args.weights) if args.weights else None,
              "weights": None if fitted is None else {method: fitted[method]["weights"] for method in WEIGHTED},
              "recipe": recipe, "recipe_sha256": recipe_sha, "seconds": round(time.time() - started, 1),
              "methods": results, "gate1": gate,
              "outcomes": {"columns": [*OUTCOMES, "predictions differ"], "per_range_bin": outcomes.tolist()},
              "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    stem = f"fusion_{args.role}" + ("_temperatures" if args.temperatures else "") + ("_sample" if sample else "")
    path = results_dir("eval") / f"{stem}.json"
    write_json(path, report)
    confusions = results_dir("eval") / f"{stem}_frame_confusions.npz"
    np.savez_compressed(confusions, groups=np.array(evaluators[EXPERTS[0]].groups),
                        **{name: np.stack(evaluators[name].per_frame) for name in methods})
    show(report, cfg)
    print(f"written: {path} and {confusions.name}")
    if args.store:
        hf_store.upload("checkpoints", {f"{folder}/report.json": path, f"{folder}/frame_confusions.npz": confusions})
        print(f"stored in the checkpoint repo under {folder}/")
    return 0


def show(report: dict, cfg: dict) -> None:
    """Print a report of this script (also one fetched from the checkpoint repo)."""
    results, gate, sources, temperatures = report["methods"], report["gate1"], report["sources"], report["temperatures"]
    methods = list(results)
    edges, n_bins = cfg["range_bins"], len(cfg["range_bins"]) - 1
    outcomes = np.array(report["outcomes"]["per_range_bin"])
    points = results[EXPERTS[0]]["points"]
    print(f"\n=== fusion without training on {report['role']}: {report['frames']} frames, {points:,} scored points"
          + (" (A SAMPLE of the split, not its result)" if report["sample_only"] else "") + " ===")
    print("outputs from: " + " | ".join(
        f"{expert} " + ("of unknown source (no source.json)" if not sources[expert] else
                        "UNTRAINED weights" if sources[expert].get("untrained") else
                        f"checkpoint {str(sources[expert].get('checkpoint_sha256'))[:12]}, epoch {sources[expert].get('epoch')}")
        for expert in EXPERTS))
    print("temperatures: " + ", ".join(f"{expert} {temperatures[expert]:.4f}" for expert in EXPERTS)
          + (" (every T = 1: the outputs as stored)" if not report["temperatures_file"] else
             " (from a SAMPLE fit, not the fitted ones)" if report["temperatures_from_a_sample_fit"] else
             " (fitted on router_train)"))
    if report.get("weights"):
        print("weights of baselines 4 and 5 fitted on router_train (scripts/fit_weights.py); global: "
              + ", ".join(f"{expert} {report['weights']['global_weights'][expert]:.4f}" for expert in EXPERTS))
    print(f"{'':<33}{'mIoU':>6}{'mIoU-17':>9}{'accuracy':>10}{'mIoU 30 m+':>12}{'ECE':>8}{'NLL':>8}{'Brier':>8}")
    for name in methods:
        r = results[name]
        line = (f"{LABELS[name]:<33}{percent(r['miou'])}{percent(r['miou_seen_classes'], 9)}{percent(r['accuracy'], 10)}"
                f"{percent(r['far']['miou'], 12)}")
        print(line + (f"{100 * r['ece']:8.2f}{r['nll']:8.4f}{r['brier']:8.4f}" if "ece" in r else
                      f"{'-':>8}{'-':>8}{'-':>8}"))
    print("exact mIoU (%): " + ", ".join(f"{SHORT[name]} {100 * results[name]['miou']:.3f}" for name in methods))
    print("(mIoU-17: without " + ", ".join(cfg["seen_class_miou_excludes"]) + ". The last two rows use the labels: "
          "they are ceilings, not methods.)")

    print("\nIoU per class (%; n/a = no labelled point of the class in this split):")
    print(f"  {'':<14}" + "".join(f"{SHORT[name]:>11}" for name in methods))
    for class_name in cfg["class_names"]:
        print(f"  {class_name:<14}" + "".join(percent(results[name]["iou"][class_name], 11) for name in methods))
    print("\nmIoU per range bin (%; 3D distance):")
    print(f"  {'':<10}{'points':>13}" + "".join(f"{SHORT[name]:>11}" for name in methods))
    names = []
    for index in range(n_bins):
        low, high = edges[index], edges[index + 1]
        names.append(f"{low:g}+ m" if np.isinf(high) else f"{low:g}-{high:g} m")
        print(f"  {names[-1]:<10}{results[EXPERTS[0]]['range_bins'][index]['points']:>13,}"
              + "".join(percent(results[name]["range_bins"][index]["miou"], 11) for name in methods))

    print("\nwhere the experts are right (% of the labelled points of each range bin):")
    print(f"  {'':<10}" + "".join(f"{column:>20}" for column in [*OUTCOMES, "predictions differ"]))
    for name, row in [*zip(names, outcomes), ("all", outcomes.sum(axis=0))]:
        total = row[:4].sum()
        print(f"  {name:<10}" + "".join(f"{100 * value / total if total else float('nan'):>20.1f}" for value in row))

    best, best_miou = gate["best_single"], gate["best_single_miou"]
    print("\nGate 1 (PLAN section 6), the parts that need no training:")
    print(f"  best single expert: {best}, {100 * best_miou:.1f}% mIoU")
    print(f"  oracle - best single expert: {100 * gate['oracle_minus_best_single']:+.1f} mIoU points "
          "(the gate asks for about 3 or more)")
    for name, label in AVERAGES.items():
        closed = gate[f"{name}_gap_closed"]
        print(f"  {label} - best single expert: {100 * gate[f'{name}_minus_best_single']:+.1f} mIoU points"
              + (f" ({100 * closed:.0f}% of the way to the oracle)" if closed is not None and closed > 0 else
                 " (no gain over the best single expert)"))
    print("  not measured here: the one-seed stacking run, which the gate also asks for")


if __name__ == "__main__":
    sys.exit(run_masked(main))
