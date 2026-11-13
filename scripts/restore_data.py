"""Restore the compact data to the KITTI layout that the upstream code reads (docs/PLAN.md §12).

    python scripts/restore_data.py --roles expert_train                             # for a training session
    python scripts/restore_data.py --sequences 4 --compare-with /tmp/originals     # the pilot

Downloads the needed shards from the private data repo, checks each against the
sha256 in manifest.json, and writes

    <out>/dataset/sequences/SS/velodyne/NNNNNN.bin    float32 x, y, z, remission
    <out>/dataset/sequences/SS/labels/NNNNNN.label    uint32, a raw label of the stored class

Then it checks the files on disk (every frame present, sizes equal to the point
counts in the manifest; for whole roles also protocol.splits.check_on_disk).
With --compare-with it also compares every restored frame with the original files
saved by `pack_data.py --keep-originals`.

Safe to repeat: a shard that is already restored is skipped. Downloaded shards are
deleted once restored. Writes results/data/restore_report.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import compact, splits  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

# Largest float32 rounding step below 327 m, halved: writing xyz/100 as float32 can move
# a coordinate by this much on top of the 0.5 cm rounding of the stored integers.
FLOAT32_SLACK_M = float(np.spacing(np.float32(compact.MAX_ABS_M))) / 2
MB = 1e6


def frame_paths(root: Path, sequence: int, frame: int) -> tuple[Path, Path]:
    folder = root / "dataset" / "sequences" / f"{sequence:02d}"
    return folder / "velodyne" / f"{frame:06d}.bin", folder / "labels" / f"{frame:06d}.label"


def restore_shard(description: dict, out: Path, local_shards: Path | None, keep: bool) -> dict:
    """Restore one shard. Runs in a worker thread. Returns timing and size numbers."""
    sequence, name = description["sequence"], description["file"]
    marker = out / "dataset" / "sequences" / f"{sequence:02d}" / f".shard{description['shard']:03d}.restored"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == description["sha256"]:
        return {"file": name, "skipped": True}

    start = time.time()
    path = local_shards / name if local_shards else hf_store.download("data", name, out / "_shards")
    download_seconds = time.time() - start
    if compact.sha256_of(path) != description["sha256"]:
        raise compact.CompactError(f"{name}: sha256 differs from manifest.json (damaged download or wrong file)")
    shard = compact.read_shard(path)
    if (int(shard["sequence"]) != sequence or shard["points"].tolist() != description["points_per_frame"]
            or shard["frames"].tolist() != list(range(description["first_frame"],
                                                      description["first_frame"] + description["frames"]))):
        raise compact.CompactError(f"{name}: frames or point counts differ from manifest.json")

    written = 0
    for index, frame in enumerate(shard["frames"].tolist()):
        points, raw_labels = compact.decode_frame(*compact.frame_of(shard, index))
        scan_path, label_path = frame_paths(out, sequence, frame)
        scan_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        scan_path.write_bytes(points.astype("<f4").tobytes())
        label_path.write_bytes(raw_labels.astype("<u4").tobytes())
        written += points.nbytes + raw_labels.nbytes
    marker.write_text(description["sha256"], encoding="utf-8")
    if not local_shards and not keep:
        path.unlink()
    return {"file": name, "skipped": False, "download_seconds": download_seconds, "shard_bytes": description["bytes"],
            "seconds": time.time() - start, "written_bytes": written, "frames": description["frames"]}


def check_sequence(out: Path, sequence: int, descriptions: list[dict]) -> list[str]:
    """Problems with the restored files of one sequence (empty list = fine)."""
    problems = []
    expected = {d["first_frame"] + i: n for d in descriptions for i, n in enumerate(d["points_per_frame"])}
    scan_dir, label_dir = (p.parent for p in frame_paths(out, sequence, 0))
    for folder, suffix, bytes_per_point in ((scan_dir, ".bin", 16), (label_dir, ".label", 4)):
        found = {int(p.stem): p.stat().st_size for p in folder.glob(f"*{suffix}")} if folder.is_dir() else {}
        if set(found) != set(expected):
            problems.append(f"seq {sequence:02d}: {len(found)} {suffix} files on disk, {len(expected)} expected")
        wrong = [f for f in set(found) & set(expected) if found[f] != expected[f] * bytes_per_point]
        if wrong:
            problems.append(f"seq {sequence:02d}: {len(wrong)} {suffix} files with the wrong size, e.g. frame {min(wrong)}")
    return problems


def compare_sequence(out: Path, originals: Path, sequence: int, frames: list[int]) -> dict:
    """Compare restored frames with the original files. Runs in a worker thread."""
    result = {"frames": 0, "points": 0, "missing_originals": 0, "count_mismatches": 0, "label_mismatches": 0,
              "max_xyz_error_m": 0.0, "max_remission_error": 0.0}
    for frame in frames:
        original_scan, original_label = frame_paths(originals, sequence, frame)
        if not (original_scan.exists() and original_label.exists()):
            result["missing_originals"] += 1
            continue
        restored_scan, restored_label = frame_paths(out, sequence, frame)
        a = np.fromfile(original_scan, dtype="<f4").reshape(-1, 4)
        b = np.fromfile(restored_scan, dtype="<f4").reshape(-1, 4)
        result["frames"] += 1
        if a.shape != b.shape:
            result["count_mismatches"] += 1
            continue
        difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
        result["points"] += len(a)
        result["max_xyz_error_m"] = max(result["max_xyz_error_m"], float(difference[:, :3].max()))
        result["max_remission_error"] = max(result["max_remission_error"], float(difference[:, 3].max()))
        result["label_mismatches"] += int((compact.map_labels(np.fromfile(original_label, dtype="<u4"))
                                           != compact.map_labels(np.fromfile(restored_label, dtype="<u4"))).sum())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--roles", nargs="*", default=[], choices=splits.ROLES, help="restore whole roles")
    parser.add_argument("--sequences", type=int, nargs="*", default=[], help="restore single sequences")
    parser.add_argument("--out", type=Path, default=Path("/tmp/data"), help="the KITTI layout is written to <out>/dataset")
    parser.add_argument("--shards", type=Path, metavar="DIR",
                        help="read shards and manifest.json from this local folder instead of the data repo")
    parser.add_argument("--compare-with", type=Path, metavar="DIR", help="original files from pack_data.py --keep-originals")
    parser.add_argument("--keep-shards", action="store_true", help="keep downloaded shards after restoring them")
    parser.add_argument("--allow-partial", action="store_true", help="accept smoke-test shards that do not cover a sequence")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    wanted = sorted({s for role in args.roles for s in splits.sequences(role)} | set(args.sequences))
    if not wanted:
        parser.error("name what to restore with --roles and/or --sequences")

    started = time.time()
    if args.shards:
        manifest = json.loads((args.shards / "manifest.json").read_text(encoding="utf-8"))
    else:
        found = hf_store.check("data", write=False)
        print(f"data repo: {found['repo']} (private)", flush=True)
        manifest = json.loads(hf_store.download("data", "manifest.json", args.out / "_shards").read_text(encoding="utf-8"))
    if manifest["format_version"] != compact.FORMAT_VERSION:
        raise compact.CompactError(f"manifest format version {manifest['format_version']}")
    not_ready = [f"{s:02d}" for s in wanted
                 if not manifest["sequences"].get(f"{s:02d}", {}).get("complete") and not args.allow_partial]
    if not_ready:
        raise compact.CompactError(f"sequences {not_ready} are not completely in the data source yet; run pack_data.py")
    todo = [d for d in manifest["shards"] if d["sequence"] in wanted]
    print(f"restoring sequences {[f'{s:02d}' for s in wanted]}: {len(todo)} shards, "
          f"{sum(d['frames'] for d in todo)} frames, {sum(d['points'] for d in todo):,} points", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for result in pool.map(lambda d: restore_shard(d, args.out, args.shards, args.keep_shards), todo):
            results.append(result)
            print(f"  {result['file']}: " + ("already restored" if result["skipped"] else
                                              f"{result['frames']} frames in {result['seconds']:.1f} s"), flush=True)

        problems = [p for s in wanted for p in check_sequence(args.out, s, [d for d in todo if d["sequence"] == s])]
        role_frames = {}
        if not problems:
            for role in args.roles:
                role_frames[role] = splits.check_on_disk(args.out / "dataset", role)  # raises ProtocolError on a problem

        comparison = None
        if args.compare_with and not problems:
            parts = []
            for s in wanted:
                frames = [d["first_frame"] + i for d in todo if d["sequence"] == s for i in range(d["frames"])]
                chunks = [c.tolist() for c in np.array_split(np.array(frames), args.workers) if len(c)]
                parts += list(pool.map(lambda c, s=s: compare_sequence(args.out, args.compare_with, s, c), chunks))
            comparison = {key: (max if key.startswith("max_") else sum)(p[key] for p in parts) for key in parts[0]}

    seconds = time.time() - started
    restored = [r for r in results if not r["skipped"]]
    report = {
        "sequences": wanted, "roles": args.roles, "shards": len(todo), "shards_restored_now": len(restored),
        "frames": sum(d["frames"] for d in todo), "points": sum(d["points"] for d in todo),
        "written_bytes": sum(r["written_bytes"] for r in restored),
        "downloaded_bytes": sum(r["shard_bytes"] for r in restored) if not args.shards else 0,
        "seconds": round(seconds, 1), "problems": problems, "frames_checked_by_role": role_frames,
        "comparison_with_originals": comparison,
    }

    print("\n=== restore report ===")
    print(f"{report['frames']} frames, {report['points']:,} points under {args.out / 'dataset'}; "
          f"{len(restored)} of {len(todo)} shards restored now, {seconds:.0f} s in total")
    if restored:
        print(f"written {report['written_bytes'] / 1e9:.2f} GB"
              + (f"; downloaded {report['downloaded_bytes'] / 1e9:.2f} GB" if report["downloaded_bytes"] else ""))
    print("files on disk: " + ("every frame present with the point count of the manifest" if not problems
                               else "PROBLEMS:\n  " + "\n  ".join(problems)))
    for role, n in role_frames.items():
        print(f"split check on disk, {role}: {n} frames OK")
    ok = not problems
    if comparison:
        xyz_cm, slack_cm = 100 * comparison["max_xyz_error_m"], 100 * FLOAT32_SLACK_M
        compared_all = comparison["frames"] == report["frames"] and comparison["missing_originals"] == 0
        passed = (compared_all and comparison["count_mismatches"] == 0 and comparison["label_mismatches"] == 0
                  and comparison["max_xyz_error_m"] <= compact.MAX_XYZ_ERROR_M + FLOAT32_SLACK_M
                  and comparison["max_remission_error"] <= compact.MAX_INTENSITY_ERROR + 1e-6)
        report["comparison_passed"] = passed
        ok = ok and passed
        print(f"compared with the originals: {comparison['frames']} frames, {comparison['points']:,} points"
              + (f" ({comparison['missing_originals']} frames have no original file)" if not compared_all else ""))
        print(f"  frames with a different point count: {comparison['count_mismatches']}")
        print(f"  points whose mapped label differs:   {comparison['label_mismatches']}")
        print(f"  largest xyz error: {xyz_cm:.4f} cm (allowed: 0.5 cm from rounding to 1 cm, plus up to "
              f"{slack_cm:.4f} cm because the restored file is float32)")
        print(f"  largest remission error: {comparison['max_remission_error']:.5f} "
              f"(allowed {compact.MAX_INTENSITY_ERROR:.5f})")
        print("  comparison:", "PASSED" if passed else "FAILED")
    write_json(results_dir("data") / "restore_report.json", report)
    print("restore:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
