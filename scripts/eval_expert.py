"""Score one expert's stored outputs on a router-side split (docs/PLAN.md §8 baseline 1, §9).

    python scripts/eval_expert.py --expert spunet --role router_dev
    python scripts/eval_expert.py --expert cenet --role router_dev

Reads the per-point outputs written by scripts/dump_spunet.py or dump_cenet.py, the
labels and the point positions, and reports every metric of PLAN §9 with the code in
eval/metrics.py: mIoU over the 19 classes, mIoU over the 17 classes the router side
trains on, IoU per class, mIoU per range bin and for points at 30 m or more, and
ECE, NLL and Brier score. The expert's distribution for a point is softmax(logp),
which is exp(logp) without the rounding of the stored float16 values.

For error analysis it also prints, per class, recall, precision and the class its
points are most often taken for, and saves the confusion matrix. These describe the
errors; they are not among the metrics of PLAN §9.

Only router_train and router_dev can be scored here. final_eval is scored once, by
its own script, after everything is frozen (PLAN §4 rule 6). Needs no GPU.
Writes results/eval/<expert>_<role>.json.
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
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLES = ("router_train", "router_dev")  # never final_eval


def frame_inputs(dump_root: Path, data_root: Path, expert: str, sequence: int, frame: int):
    """(train ids, xyz, class probabilities) of one frame, each with one row per point of the scan."""
    scan_file = dumps.scan_path(data_root, sequence, frame)
    label_file = Path(str(scan_file).replace("velodyne", "labels")).with_suffix(".label")
    xyz = np.fromfile(scan_file, dtype="<f4").reshape(-1, 4)[:, :3]
    target = metrics.train_ids(compact.map_labels(np.fromfile(label_file, dtype="<u4")))
    logp = dumps.read_frame(dump_root, expert, sequence, frame).astype(np.float64)
    if len(logp) != len(xyz) or len(target) != len(xyz):
        raise dumps.DumpError(f"{splits.frame_id(sequence, frame)}: {len(logp)} output rows, {len(xyz)} points, "
                              f"{len(target)} labels")
    prob = np.exp(logp - logp.max(axis=1, keepdims=True))
    return target, xyz, prob / prob.sum(axis=1, keepdims=True)


def class_diagnostics(confusion: np.ndarray, names: list[str]) -> dict:
    """Per class: recall, precision and the most frequent wrong answer. `confusion`: row = true, column = predicted."""
    out = {}
    for c, name in enumerate(names):
        truth, predicted, hit = int(confusion[c].sum()), int(confusion[:, c].sum()), int(confusion[c, c])
        wrong = confusion[c].copy()
        wrong[c] = 0
        other = int(wrong.argmax())
        confused = truth > 0 and wrong[other] > 0
        out[name] = {"points": truth, "recall": hit / truth if truth else None,
                     "precision": hit / predicted if predicted else None,
                     "mostly_taken_for": names[other] if confused else None,
                     "taken_for_share": float(wrong[other] / truth) if confused else None}
    return out


def percent(value: float | None) -> str:
    return "  n/a" if value is None else f"{100 * value:5.1f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expert", required=True, choices=dumps.EXPERTS)
    parser.add_argument("--role", required=True, choices=ROLES)
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="score only N frames spread evenly over the role (a sample, not the split's result)")
    args = parser.parse_args()

    frames = dumps.sample_frames(args.role, args.frames_per_role)
    splits.check_not_expert(frames)
    missing = [f for f in frames if not dumps.frame_path(args.dumps, args.expert, *splits.parse_frame_id(f)).exists()]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} frames of {args.role} have no {args.expert} output under "
              f"{args.dumps}, e.g. {missing[0]}. Write them first (scripts/dump_{args.expert}.py --roles {args.role}).")
        return 1
    source_file = args.dumps / args.expert / "source.json"
    source = json.loads(source_file.read_text(encoding="utf-8")) if source_file.exists() else {}

    evaluator = metrics.Evaluator(per_frame=True)
    started = time.time()
    for done, name in enumerate(frames, start=1):
        sequence, frame = splits.parse_frame_id(name)
        target, xyz, prob = frame_inputs(args.dumps, args.data_root, args.expert, sequence, frame)
        evaluator.add(target, xyz, prob=prob, group=sequence)
        if done % 200 == 0 or done == len(frames):
            print(f"  {done}/{len(frames)} frames, {(time.time() - started) / done:.3f} s per frame", flush=True)
    result = evaluator.summary()
    confusion = evaluator.confusion.sum(axis=0)
    diagnostics = class_diagnostics(confusion, evaluator.cfg["class_names"])
    sample = args.frames_per_role is not None and len(frames) < len(splits.frames(args.role))
    report = {"expert": args.expert, "role": args.role, "sample_only": sample, "frames": len(frames),
              "source": source, "seconds": round(time.time() - started, 1), **result,
              "class_diagnostics": diagnostics, "confusion_rows_true_columns_predicted": confusion.tolist()}
    name = f"{args.expert}_{args.role}" + ("_sample" if sample else "")
    write_json(results_dir("eval") / f"{name}.json", report)
    np.save(results_dir("eval") / f"{name}_frame_confusions.npy", np.stack(evaluator.per_frame))  # for the bootstrap

    cfg = evaluator.cfg
    print(f"\n=== {args.expert} on {args.role}: {len(frames)} frames, {result['points']:,} scored points"
          + (" (A SAMPLE of the split, not its result)" if sample else "") + " ===")
    if source:
        print("outputs from: " + ("UNTRAINED weights" if source.get("untrained") else
                                  f"checkpoint {str(source.get('checkpoint_sha256'))[:12]}, epoch {source.get('epoch')}"))
    print(f"mIoU over the 19 classes:               {percent(result['miou'])}%")
    print(f"mIoU over the 17 router-side classes:   {percent(result['miou_seen_classes'])}%  "
          f"(without {', '.join(cfg['seen_class_miou_excludes'])})")
    print(f"point accuracy:                         {percent(result['accuracy'])}%")
    print("IoU per class (%; n/a = no labelled point of the class in this split):")
    names = cfg["class_names"]
    for row in range(0, len(names), 5):
        print("  " + " | ".join(f"{n} {percent(result['iou'][n])}" for n in names[row:row + 5]))
    print("per class: labelled points, recall and precision (%), and what its points are most often taken for:")
    width = max(len(n) for n in names)
    for n in names:
        d = diagnostics[n]
        if not d["points"]:
            print(f"  {n:<{width}}  no labelled point" + (f" | precision {percent(d['precision'])}"
                                                           if d["precision"] is not None else ""))
            continue
        print(f"  {n:<{width}} {d['points']:>12,} | recall {percent(d['recall'])} | precision {percent(d['precision'])} | "
              + (f"taken for {d['mostly_taken_for']} {percent(d['taken_for_share'])}%" if d["mostly_taken_for"]
                 else "never taken for another class"))
    print("mIoU per range bin (3D distance):")
    for b in result["range_bins"]:
        high = "+" if b["to_m"] is None else f"-{b['to_m']:g}"
        print(f"  {b['from_m']:g}{high} m: {percent(b['miou'])}%  ({b['points']:,} points)")
    print(f"  far subset, {result['far']['from_m']:g} m and more: {percent(result['far']['miou'])}%  "
          f"({result['far']['points']:,} points)")
    print(f"calibration: ECE {100 * result['ece']:.2f}% | NLL {result['nll']:.4f} | Brier {result['brier']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
