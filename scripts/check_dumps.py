"""The alignment test for expert outputs (docs/PLAN.md §5.3, §13).

    python scripts/check_dumps.py --experts spunet --roles router_dev
    python scripts/check_dumps.py --experts spunet cenet --roles router_train router_dev

For sample frames (10 per role by default, spread evenly) and every expert it checks:

  - the output has one row per point of the scan, and 19 columns of float16;
  - every value is finite and every row is a distribution (exp(row) sums to 1 within 0.001);
  - the expert's most likely class agrees with the label far more often than chance
    (1 in 19 = 5%). The limit is --min-accuracy, counted over all sample frames.

The last check is what catches rows stored in another point order. It needs a
trained model; for outputs of an untrained one pass --min-accuracy 0, which leaves
the form checks only. Writes results/dumps/check_<expert>.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402
from scripts.dump_spunet import sample_frames, scan_path  # noqa: E402


def frame_labels(data_root: Path, sequence: int, frame: int) -> np.ndarray:
    """Train ids (0..18, 255 = unlabeled) of a scan's points, from its .label file."""
    path = Path(str(scan_path(data_root, sequence, frame)).replace("velodyne", "labels")).with_suffix(".label")
    return metrics.train_ids(compact.map_labels(np.fromfile(path, dtype="<u4")))


def check_expert(dump_root: Path, data_root: Path, expert: str, frames: list[str]) -> dict:
    rows, problems, scored, correct, worst = [], [], 0, 0, 0.0
    for frame_name in frames:
        sequence, frame = splits.parse_frame_id(frame_name)
        path = dumps.frame_path(dump_root, expert, sequence, frame)
        if not path.exists():
            problems.append(f"{frame_name}: no output file")
            continue
        points = scan_path(data_root, sequence, frame).stat().st_size // 16
        result = dumps.check_frame(dumps.read_frame(dump_root, expert, sequence, frame), points,
                                   frame_labels(data_root, sequence, frame))
        problems += [f"{frame_name}: {p}" for p in result["problems"]]
        scored += result.get("scored_points", 0)
        correct += result.get("correct", 0)
        if result.get("finite"):
            worst = max(worst, result["max_row_sum_error"])
        rows.append({"frame": frame_name, "points": points, **{k: v for k, v in result.items() if k != "problems"}})
    return {"expert": expert, "frames": len(frames), "frames_checked": len(rows), "problems": problems,
            "scored_points": scored, "accuracy": correct / scored if scored else None,
            "max_row_sum_error": worst, "per_frame": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--experts", nargs="+", default=["spunet"], choices=dumps.EXPERTS)
    parser.add_argument("--roles", nargs="+", default=["router_dev"], choices=splits.ROUTER_SIDE_ROLES)
    parser.add_argument("--frames-per-role", type=int, default=10)
    parser.add_argument("--min-accuracy", type=float, default=0.5,
                        help="lowest accepted share of labelled points whose most likely class is the label")
    args = parser.parse_args()

    frames = [frame for role in args.roles for frame in sample_frames(role, args.frames_per_role)]
    failed = False
    for expert in args.experts:
        result = check_expert(args.dumps, args.data_root, expert, frames)
        accuracy = result["accuracy"]
        low = accuracy is None or accuracy < args.min_accuracy
        ok = not result["problems"] and not low
        failed |= not ok
        result.update({"min_accuracy": args.min_accuracy, "passed": ok, "roles": args.roles})
        write_json(results_dir("dumps") / f"check_{expert}.json", result)
        print(f"{expert}: {result['frames_checked']} of {result['frames']} sample frames from {args.roles}")
        print(f"  rows equal the scan's point count, float16, finite, rows are distributions: "
              + ("yes" if not result["problems"] else f"NO, {len(result['problems'])} problems"))
        for problem in result["problems"][:10]:
            print(f"    {problem}")
        print(f"  largest |sum(exp(row)) - 1|: {result['max_row_sum_error']:.2e} (allowed {dumps.SUM_TOLERANCE})")
        print("  most likely class equals the label: "
              + (f"{100 * accuracy:.1f}% of {result['scored_points']:,} labelled points" if accuracy is not None else "n/a")
              + f" (chance is 5.3%; required {100 * args.min_accuracy:.0f}%)" + (" -> TOO LOW" if low else ""))
        print(f"  {expert}: {'PASSED' if ok else 'FAILED'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
