"""What RQ5's rule does to real scans, measured before any RQ5 code is written (docs/PLAN.md §10 RQ5, §6 S3).

    python scripts/probe_rows.py --role router_dev --frames 40

RQ5 asks how much each method loses when half of the 64 laser rows are removed at test time, "rows assigned by
elevation angle over +3 to -25 degrees" (PLAN §10). That is the row of CENet's range image: upstream's projection
(CENet's common/laserscan.py) gives a point of pitch p the row floor(64 * (1 - (p + 25 deg) / 28 deg)), clipped to
0..63, computed in float32. The HDL-64E's lasers are not evenly spaced in pitch, so these rows need not be its
lasers. This script reads only scans, never labels, and reports over the chosen scans:

1. the plan's rule: the share of points in the even rows (what is kept when the odd rows are removed), overall and
   per range bin, and the number of rows without any point;
2. the laser lines in the stored point order. If a scan is stored laser by laser, each laser sweeping once around,
   a new line starts wherever the azimuth jumps by more than 180 degrees. Reported: the number of such lines, the
   spread of the pitch within a line, the share of neighbouring lines whose mean pitch falls from one to the next,
   and the share of points that keeping every other line would keep, overall and per range bin;
3. if upstream CENet's checkout can be used (experts/upstream.py), how many points' rows differ between this script
   and upstream's own projection.

Nothing is written or stored. Needs no GPU.
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from scripts._common import run_masked  # noqa: E402

FOV_UP, FOV_DOWN, ROWS, WIDTH = 3.0, -25.0, 64, 2048   # CENet's sensor settings (its arch configs)


def rows_of(xyz: np.ndarray) -> np.ndarray:
    """The range-image row of every point, as upstream's LaserScan.do_range_projection computes it (float32)."""
    xyz = np.asarray(xyz, dtype=np.float32)
    fov_up, fov_down = FOV_UP / 180.0 * np.pi, FOV_DOWN / 180.0 * np.pi
    fov = abs(fov_down) + abs(fov_up)
    depth = np.linalg.norm(xyz, 2, axis=1)
    pitch = np.arcsin(xyz[:, 2] / depth)
    proj_y = (1.0 - (pitch + abs(fov_down)) / fov) * ROWS
    return np.maximum(0, np.minimum(ROWS - 1, np.floor(proj_y))).astype(np.int64)


def lines_of(xyz: np.ndarray) -> np.ndarray:
    """A line number per point: a new line starts wherever the azimuth jumps by more than 180 degrees."""
    yaw = np.arctan2(np.asarray(xyz[:, 1], dtype=np.float64), np.asarray(xyz[:, 0], dtype=np.float64))
    return np.concatenate([[0], np.cumsum(np.abs(np.diff(yaw)) > np.pi)]).astype(np.int64)


def probe(xyz: np.ndarray, edges: list[float]) -> dict:
    """The numbers of one scan (see the module text)."""
    rows, lines = rows_of(xyz), lines_of(xyz)
    bins = metrics.range_bin(xyz, edges)
    pitch = np.degrees(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    count = lines.max() + 1
    mean = np.bincount(lines, weights=pitch, minlength=count) / np.maximum(np.bincount(lines, minlength=count), 1)
    spread = [float(pitch[lines == line].std()) for line in range(count) if (lines == line).sum() > 1]

    def kept(mask: np.ndarray) -> dict:
        return {"all": float(mask.mean()),
                **{b: float(mask[bins == b].mean()) if (bins == b).any() else None for b in range(len(edges) - 1)}}

    return {"points": len(xyz), "empty_rows": int(ROWS - len(np.unique(rows))), "rows_even": kept(rows % 2 == 0),
            "lines": int(count), "line_pitch_spread_median": statistics.median(spread) if spread else None,
            "lines_falling": float((np.diff(mean) < 0).mean()) if count > 1 else None,
            "lines_even": kept(lines % 2 == 0)}


def upstream_rows(path: Path):
    """Upstream CENet's own rows for a scan, or None if its checkout cannot be used here."""
    try:
        from experts import upstream
        folder = upstream.use("cenet")
        sys.path.insert(0, str(folder))
        from common.laserscan import LaserScan
    except Exception as error:  # noqa: BLE001 - a missing checkout only skips the comparison
        return None, f"{type(error).__name__}: {error}"
    scan = LaserScan(project=True, H=ROWS, W=WIDTH, fov_up=FOV_UP, fov_down=FOV_DOWN)
    scan.open_scan(str(path))
    return np.asarray(scan.proj_y, dtype=np.int64), None


def spread(values: list) -> str:
    values = [v for v in values if v is not None]
    return "n/a" if not values else f"median {statistics.median(values):.4f}, min {min(values):.4f}, max {max(values):.4f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", default="router_dev", choices=splits.ROUTER_SIDE_ROLES)
    parser.add_argument("--frames", type=int, default=40, help="scans spread evenly over the role")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--compare-upstream", type=int, default=3, metavar="N",
                        help="compare the rows with upstream CENet's projection on the first N scans (0: never)")
    args = parser.parse_args()

    frames = dumps.sample_frames(args.role, args.frames)
    missing = [f for f in frames if not dumps.scan_path(args.data_root, *splits.parse_frame_id(f)).exists()]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} scans are not under {args.data_root}, e.g. {missing[0]}. "
              f"Run scripts/restore_data.py --roles {args.role} first.")
        return 1
    edges = metrics.load_config()["range_bins"]
    results, compared = [], []
    for index, name in enumerate(frames):
        path = dumps.scan_path(args.data_root, *splits.parse_frame_id(name))
        xyz = np.fromfile(path, dtype="<f4").reshape(-1, 4)[:, :3]
        results.append(probe(xyz, edges))
        if index < args.compare_upstream:
            theirs, why = upstream_rows(path)
            if theirs is None:
                print(f"upstream CENet not usable here, no comparison of the rows ({why})")
                args.compare_upstream = 0
            else:
                compared.append(int((theirs != rows_of(xyz)).sum()))

    print(f"\n=== RQ5 probe on {args.role}: {len(frames)} scans, {sum(r['points'] for r in results):,} points; "
          "scans only, no label read ===")
    print(f"plan's rule, rows of CENet's range image ({ROWS} rows over {FOV_UP:+g} to {FOV_DOWN:+g} deg):")
    print(f"  rows without any point: {spread([r['empty_rows'] for r in results])}")
    print(f"  share of points in even rows (kept): {spread([r['rows_even']['all'] for r in results])}")
    names = [f"{edges[b]:g}+ m" if np.isinf(edges[b + 1]) else f"{edges[b]:g}-{edges[b + 1]:g} m" for b in range(len(edges) - 1)]
    for b, name in enumerate(names):
        print(f"    {name:<8} {spread([r['rows_even'][b] for r in results])}")
    print("laser lines from the stored point order (a new line where the azimuth jumps by more than 180 deg):")
    print(f"  lines per scan: {spread([r['lines'] for r in results])}")
    print(f"  pitch spread within a line, deg (median over its lines): {spread([r['line_pitch_spread_median'] for r in results])}")
    print(f"  share of neighbouring lines whose mean pitch falls: {spread([r['lines_falling'] for r in results])}")
    print(f"  share of points on even lines (kept if every other line is removed): {spread([r['lines_even']['all'] for r in results])}")
    for b, name in enumerate(names):
        print(f"    {name:<8} {spread([r['lines_even'][b] for r in results])}")
    if compared:
        print(f"rows that differ from upstream CENet's own projection: {compared} points in the first {len(compared)} scans")
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
