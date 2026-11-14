"""How far the points reach, and the check that the voxel expert clamps none of them (docs/PLAN.md §5.1 item 2).

    python scripts/data_extent.py

Upstream Pointcept clamps every coordinate into x, y within 35.2 m and z in [-4, 2] m:
a point outside is moved onto the box face. Our box (experts/spunet.py) is meant to
clamp nothing. From the packed data this script reports, per role,

  - the smallest and largest x, y, z and the largest distance, for all points and for
    labelled points;
  - how many labelled points upstream's box would have moved;
  - how many points our box moves, which must be 0 for every role;
  - the share of labelled points in each range bin of configs/metrics.yaml, and how many
    labelled points lie farther than 50 m.

Reads the shards from the private data repo (or from --shards DIR). Only counts are
computed; no model is involved and no label of any role is used for a decision.
Writes results/data/extent.json. Exit code 1 if our box would move a point.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experts import spunet  # noqa: E402
from protocol import compact, splits  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import REPO, results_dir, run_masked, write_json  # noqa: E402


# In some sequences no point farther than about 50 m has a label (found on 14 Nov); counted per role below.
LABEL_LIMIT_M = 50.05


def outside(xyz_cm: np.ndarray, box_m: tuple) -> np.ndarray:
    """True for points that np.clip with this box would move. `xyz_cm` holds integer centimetres."""
    half = len(box_m) // 2  # (low..., high...) for as many axes as xyz_cm has columns
    low, high = np.array(box_m[:half]) * 100, np.array(box_m[half:]) * 100
    return ((xyz_cm < low) | (xyz_cm > high)).any(axis=1)


def shard_stats(shard: dict, range_edges: list[float]) -> dict:
    xyz, labelled = shard["xyz"], shard["label"] != 0
    distance = np.sqrt((xyz.astype(np.float32) ** 2).sum(axis=1)) / 100
    groups = {}
    for name, mask in (("all", slice(None)), ("labelled", labelled)):
        points = xyz[mask]
        groups[name] = {"points": int(len(points)),
                        "min_m": (points.min(axis=0) / 100).tolist() if len(points) else None,
                        "max_m": (points.max(axis=0) / 100).tolist() if len(points) else None,
                        "max_distance_m": float(distance[mask].max()) if len(points) else None}
    upstream_moves = outside(xyz, spunet.UPSTREAM_CLIP_BOX)
    ours_moves = outside(xyz, spunet.CLIP_BOX)
    frame_extent = np.maximum.reduceat(np.abs(xyz).max(axis=1), shard["offsets"][:-1]) / 100
    return {
        **groups,
        "labelled_moved_by_upstream_box": int((upstream_moves & labelled).sum()),
        "labelled_beyond_35_2_m_in_x_or_y": int((outside(xyz[:, :2], (-35.2, -35.2, 35.2, 35.2)) & labelled).sum()),
        "all_moved_by_our_box": int(ours_moves.sum()),
        "labelled_per_range_bin": np.histogram(distance[labelled], bins=range_edges)[0].tolist(),
        "labelled_beyond_50_m": int((distance[labelled] > LABEL_LIMIT_M).sum()),
        "largest_frame": (float(frame_extent.max()), int(shard["sequence"]), int(shard["frames"][frame_extent.argmax()])),
    }


def merge(parts: list[dict]) -> dict:
    out = {"labelled_moved_by_upstream_box": sum(p["labelled_moved_by_upstream_box"] for p in parts),
           "labelled_beyond_35_2_m_in_x_or_y": sum(p["labelled_beyond_35_2_m_in_x_or_y"] for p in parts),
           "all_moved_by_our_box": sum(p["all_moved_by_our_box"] for p in parts),
           "labelled_per_range_bin": np.sum([p["labelled_per_range_bin"] for p in parts], axis=0).tolist(),
           "labelled_beyond_50_m": sum(p["labelled_beyond_50_m"] for p in parts)}
    extent, sequence, frame = max(p["largest_frame"] for p in parts)
    out["largest_coordinate"] = {"metres": extent, "frame": splits.frame_id(sequence, frame)}
    for name in ("all", "labelled"):
        groups = [p[name] for p in parts if p[name]["points"]]
        out[name] = {"points": sum(g["points"] for g in groups),
                     "min_m": np.min([g["min_m"] for g in groups], axis=0).tolist(),
                     "max_m": np.max([g["max_m"] for g in groups], axis=0).tolist(),
                     "max_distance_m": max(g["max_distance_m"] for g in groups)}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards", type=Path, metavar="DIR", help="read shards and manifest.json from this folder")
    parser.add_argument("--roles", nargs="+", default=list(splits.ROLES), choices=splits.ROLES)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    range_edges = [float(e) for e in yaml.safe_load((REPO / "configs" / "metrics.yaml").read_text())["range_bins"]]

    with tempfile.TemporaryDirectory() as scratch:
        if args.shards:
            manifest = json.loads((args.shards / "manifest.json").read_text(encoding="utf-8"))
        else:
            hf_store.check("data", write=False)
            manifest = json.loads(hf_store.download("data", "manifest.json", Path(scratch)).read_text(encoding="utf-8"))
        wanted = {seq: role for role in args.roles for seq in splits.sequences(role)}
        todo = [d for d in manifest["shards"] if d["sequence"] in wanted]
        missing = sorted(set(wanted) - {d["sequence"] for d in todo})
        if missing:
            print(f"STOP: sequences {missing} are not in the packed data")
            return 1

        def one(description: dict) -> tuple[str, dict]:
            path = (args.shards / description["file"] if args.shards
                    else hf_store.download("data", description["file"], Path(scratch)))
            stats = shard_stats(compact.read_shard(path), range_edges)
            if not args.shards:
                path.unlink()
            return wanted[description["sequence"]], stats

        print(f"{len(todo)} shards of roles {args.roles} ...", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(one, todo))

    report = {"upstream_box": list(spunet.UPSTREAM_CLIP_BOX), "our_box": list(spunet.CLIP_BOX),
              "range_bin_edges_m": [e if np.isfinite(e) else None for e in range_edges], "roles": {}}
    for role in args.roles:
        report["roles"][role] = merge([stats for r, stats in results if r == role])
    moved = sum(r["all_moved_by_our_box"] for r in report["roles"].values())
    report["passed"] = moved == 0
    write_json(results_dir("data") / "extent.json", report)

    print("\n=== extent of the data (metres) ===")
    for role, r in report["roles"].items():
        labelled, everything = r["labelled"], r["all"]
        bins = [100 * n / labelled["points"] for n in r["labelled_per_range_bin"]]
        print(f"{role}: {everything['points']:,} points, {labelled['points']:,} labelled")
        for name, g in (("all points", everything), ("labelled", labelled)):
            print(f"  {name:<10} x {g['min_m'][0]:.2f} .. {g['max_m'][0]:.2f} | y {g['min_m'][1]:.2f} .. {g['max_m'][1]:.2f}"
                  f" | z {g['min_m'][2]:.2f} .. {g['max_m'][2]:.2f} | largest distance {g['max_distance_m']:.2f}")
        print(f"  largest coordinate {r['largest_coordinate']['metres']:.2f} m, in frame {r['largest_coordinate']['frame']}")
        print(f"  upstream's box would move {r['labelled_moved_by_upstream_box']:,} labelled points "
              f"({100 * r['labelled_moved_by_upstream_box'] / labelled['points']:.1f}%); "
              f"{100 * r['labelled_beyond_35_2_m_in_x_or_y'] / labelled['points']:.1f}% lie beyond 35.2 m in x or y")
        print(f"  our box moves {r['all_moved_by_our_box']} points")
        print("  labelled points per range bin [0-10, 10-20, 20-30, 30-40, 40+ m]: "
              + ", ".join(f"{b:.1f}%" for b in bins))
        print(f"  labelled points farther than 50 m: {r['labelled_beyond_50_m']:,} "
              f"({100 * r['labelled_beyond_50_m'] / labelled['points']:.2f}%)")
    print(f"\nno point of {args.roles} is clamped by our box {spunet.CLIP_BOX}: "
          + ("PASSED" if report["passed"] else f"FAILED ({moved} points would be moved)"))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
