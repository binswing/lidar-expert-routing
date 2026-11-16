"""Fusion of the two experts without any training, on a router-side split (docs/PLAN.md §6 Gate 1, §8, §9).

    python scripts/eval_fusion.py --role router_dev
    python scripts/eval_fusion.py --role router_dev --temperatures results/router/temperatures.json

Scores, from the experts' stored outputs and with the code in eval/metrics.py:

    each expert alone              baseline 1 (the same numbers as scripts/eval_expert.py)
    mean of probabilities          baseline 2
    mean of log-probabilities      baseline 3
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

Only router_train and router_dev can be scored here (PLAN §4 rule 6). Needs no GPU.
Writes results/eval/fusion_<role>.json, or fusion_<role>_temperatures.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from router import fusion  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLES = ("router_train", "router_dev")  # never final_eval
EXPERTS = dumps.EXPERTS
AVERAGES = {"mean_prob": "mean of probabilities", "mean_logprob": "mean of log-probabilities"}
CEILINGS = {"oracle": "oracle (ideal choice per point)", "either_right": "either expert right"}
OUTCOMES = ("both right", f"only {EXPERTS[0]} right", f"only {EXPERTS[1]} right", "both wrong")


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


def read_temperatures(path: Path, sources: dict) -> tuple[dict | None, str | None]:
    """({expert: T}, None) from a file of scripts/fit_temperatures.py, or (None, why it cannot be used)."""
    fitted = json.loads(path.read_text(encoding="utf-8"))
    temperatures = {}
    for expert in EXPERTS:
        entry = fitted["experts"].get(expert)
        if entry is None:
            return None, f"{path} has no temperature for {expert}"
        ours, theirs = sources[expert].get("checkpoint_sha256"), entry["source"].get("checkpoint_sha256")
        if not ours or ours != theirs:
            return None, (f"the temperature of {expert} in {path} was fitted for checkpoint {str(theirs)[:12]}, "
                          f"the outputs on disk come from {str(ours)[:12]}")
        temperatures[expert] = float(entry["temperature"])
    return temperatures, None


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
    args = parser.parse_args()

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
        temperatures, refusal = read_temperatures(args.temperatures, sources)
        if refusal:
            print("STOP: " + refusal)
            return 1
        from_sample = bool(json.loads(args.temperatures.read_text(encoding="utf-8")).get("sample_only"))
    scale = [temperatures[expert] for expert in EXPERTS]

    cfg = metrics.load_config()
    edges, n_bins = cfg["range_bins"], len(cfg["range_bins"]) - 1
    methods = [*EXPERTS, *AVERAGES, *CEILINGS]
    evaluators = {name: metrics.Evaluator() for name in methods}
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
    sample = args.frames_per_role is not None and len(frames) < len(splits.frames(args.role))
    report = {"role": args.role, "sample_only": sample, "frames": len(frames), "sources": sources,
              "temperatures": temperatures, "temperatures_file": str(args.temperatures) if args.temperatures else None,
              "temperatures_from_a_sample_fit": from_sample, "seconds": round(time.time() - started, 1),
              "methods": results, "gate1": gate,
              "outcomes": {"columns": [*OUTCOMES, "predictions differ"], "per_range_bin": outcomes.tolist()}}
    write_json(results_dir("eval") / (f"fusion_{args.role}" + ("_temperatures" if args.temperatures else "")
                                      + ("_sample" if sample else "") + ".json"), report)

    points = results[EXPERTS[0]]["points"]
    print(f"\n=== fusion without training on {args.role}: {len(frames)} frames, {points:,} scored points"
          + (" (A SAMPLE of the split, not its result)" if sample else "") + " ===")
    print("outputs from: " + " | ".join(
        f"{expert} " + ("of unknown source (no source.json)" if not sources[expert] else
                        "UNTRAINED weights" if sources[expert].get("untrained") else
                        f"checkpoint {str(sources[expert].get('checkpoint_sha256'))[:12]}, epoch {sources[expert].get('epoch')}")
        for expert in EXPERTS))
    print("temperatures: " + ", ".join(f"{expert} {temperatures[expert]:.4f}" for expert in EXPERTS)
          + (" (every T = 1: the outputs as stored)" if not args.temperatures else
             " (from a SAMPLE fit, not the fitted ones)" if from_sample else " (fitted on router_train)"))
    labels = {**{expert: expert for expert in EXPERTS}, **AVERAGES, **CEILINGS}
    print(f"{'':<33}{'mIoU':>6}{'mIoU-17':>9}{'accuracy':>10}{'mIoU 30 m+':>12}{'ECE':>8}{'NLL':>8}{'Brier':>8}")
    for name in methods:
        r = results[name]
        line = (f"{labels[name]:<33}{percent(r['miou'])}{percent(r['miou_seen_classes'], 9)}{percent(r['accuracy'], 10)}"
                f"{percent(r['far']['miou'], 12)}")
        print(line + (f"{100 * r['ece']:8.2f}{r['nll']:8.4f}{r['brier']:8.4f}" if "ece" in r else
                      f"{'-':>8}{'-':>8}{'-':>8}"))
    print("(mIoU-17: without " + ", ".join(cfg["seen_class_miou_excludes"]) + ". The last two rows use the labels: "
          "they are ceilings, not methods.)")

    short = {**{expert: expert for expert in EXPERTS}, "mean_prob": "mean-p", "mean_logprob": "mean-logp",
             "oracle": "oracle", "either_right": "either"}
    print("\nIoU per class (%; n/a = no labelled point of the class in this split):")
    print(f"  {'':<14}" + "".join(f"{short[name]:>11}" for name in methods))
    for class_name in cfg["class_names"]:
        print(f"  {class_name:<14}" + "".join(percent(results[name]["iou"][class_name], 11) for name in methods))
    print("\nmIoU per range bin (%; 3D distance):")
    print(f"  {'':<10}{'points':>13}" + "".join(f"{short[name]:>11}" for name in methods))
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
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
