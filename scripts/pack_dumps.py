"""Pack one expert's outputs into shards and store them in the private outputs repo (docs/PLAN.md §5.3).

    python scripts/pack_dumps.py --expert spunet                        # router_train and router_dev
    python scripts/pack_dumps.py --expert spunet --roles router_dev

Reads the per-frame files written by scripts/dump_spunet.py or dump_cenet.py, checks
every frame again (one row per point of its scan, float16, finite, rows are
distributions), packs up to 100 consecutive frames into one shard, reads the shard
back and compares it, and uploads it with its description in one commit. The
manifest of the expert is uploaded last.

One expert folder in the repo holds the outputs of one checkpoint: the script stops
if the repo already has outputs of another one. Outputs of untrained weights and
outputs for final_eval are never stored. Before anything is uploaded, the alignment
test of scripts/check_dumps.py runs on 10 frames per role; outputs that fail it are
not stored.

Safe to repeat: a shard that is already in the repo is skipped, so an interrupted
upload is finished by the next call. Needs the scans on disk (for the point counts)
and no GPU. Writes results/dumps/pack_<expert>.json.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import compact, dump_store, dumps, splits  # noqa: E402
from scripts import check_dumps, hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

MB = 1e6
ALIGNMENT_FRAMES = 10   # per role, as in scripts/check_dumps.py
MIN_ACCURACY = 0.5      # lowest accepted share of labelled points whose most likely class is the label


def read_frame(dump_root: Path, data_root: Path, expert: str, sequence: int, frame: int) -> dict:
    """One frame's stored output, checked against its scan. Runs in a worker thread."""
    logp = dumps.read_frame(dump_root, expert, sequence, frame)
    points = dumps.scan_path(data_root, sequence, frame).stat().st_size // 16
    result = dumps.check_frame(logp, points)
    if result["problems"]:
        raise dumps.DumpError(f"{splits.frame_id(sequence, frame)}: " + "; ".join(result["problems"]))
    extras = {name: dumps.read_frame(dump_root, expert, sequence, frame, extra=name) for name in dumps.EXTRAS[expert]}
    return {"logp": logp, "extras": extras, "max_row_sum_error": result["max_row_sum_error"]}


def pack_shard(pool: ThreadPoolExecutor, dump_root: Path, data_root: Path, expert: str, sequence: int, shard: int,
               frames: range, path: Path, source: dict) -> dict:
    """Build, check and write one shard. Returns its description (the content of its .json)."""
    start = time.time()
    loaded = list(pool.map(lambda f: read_frame(dump_root, data_root, expert, sequence, f), frames))
    logps = [item["logp"] for item in loaded]
    extras = {name: [item["extras"][name] for item in loaded] for name in dumps.EXTRAS[expert]}
    dump_store.write_shard(path, sequence, frames, logps, extras)

    written = dump_store.read_shard(path)  # read back: the file on disk must equal what was read from the frames
    same = (int(written["sequence"]) == sequence
            and np.array_equal(written["frames"], np.arange(frames.start, frames.stop))
            and np.array_equal(written["points"], [len(logp) for logp in logps])
            and np.array_equal(written["logp"], np.concatenate(logps))
            and dump_store.extra_names(written) == sorted(extras)
            and all(np.array_equal(written[dump_store.EXTRA_PREFIX + name], np.concatenate(values))
                    and written[dump_store.EXTRA_PREFIX + name].dtype == values[0].dtype
                    for name, values in extras.items()))
    if not same:
        raise dump_store.StoreError(f"{path}: the shard read back differs from the frames it was made of")
    return {
        "format_version": dump_store.FORMAT_VERSION, "expert": expert,
        "file": dump_store.shard_name(expert, sequence, shard), "sequence": sequence, "shard": shard,
        "first_frame": frames.start, "frames": len(frames), "points": int(written["offsets"][-1]),
        "points_per_frame": written["points"].tolist(), "extras": sorted(extras),
        "max_row_sum_error": max(item["max_row_sum_error"] for item in loaded),
        "bytes": path.stat().st_size, "sha256": compact.sha256_of(path),
        "checkpoint_sha256": source["checkpoint_sha256"], "pack_seconds": round(time.time() - start, 2),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expert", required=True, choices=dumps.EXPERTS)
    parser.add_argument("--roles", nargs="+", default=list(dump_store.ROLES), choices=dump_store.ROLES)
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--out", type=Path, default=Path("/tmp/dump_shards"), help="local folder for shards")
    parser.add_argument("--no-upload", action="store_true", help="write the shards and the manifest locally only")
    parser.add_argument("--keep-shards", action="store_true", help="keep the local shard files after the upload")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()
    expert, upload = args.expert, not args.no_upload

    source_file = args.dumps / expert / "source.json"
    if not source_file.exists():
        print(f"STOP: no {expert} outputs under {args.dumps} (no source.json). Write them first "
              f"(scripts/dump_{expert}.py --roles {' '.join(args.roles)}).")
        return 1
    source = json.loads(source_file.read_text(encoding="utf-8"))
    if source.get("untrained") or not source.get("checkpoint_sha256"):
        print(f"STOP: the outputs under {args.dumps / expert} come from untrained weights. They are never stored.")
        return 1

    frames = [f for role in args.roles for f in splits.frames(role)]
    splits.check_not_expert(frames)
    no_output = [f for f in frames if not dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f)).exists()]
    no_scan = [f for f in frames if not dumps.scan_path(args.data_root, *splits.parse_frame_id(f)).exists()]
    if no_output or no_scan:
        if no_output:
            print(f"STOP: {len(no_output)} of {len(frames)} frames have no {expert} output under {args.dumps}, "
                  f"e.g. {no_output[0]}. Run scripts/dump_{expert}.py --roles {' '.join(args.roles)} first.")
        if no_scan:
            print(f"STOP: {len(no_scan)} of {len(frames)} scans are not on disk, e.g. {no_scan[0]}. "
                  f"Run scripts/restore_data.py --roles {' '.join(args.roles)} first.")
        return 1

    # the alignment test of PLAN §5.3 once more: what fails it is not stored
    sample = [f for role in args.roles for f in dumps.sample_frames(role, ALIGNMENT_FRAMES)]
    alignment = check_dumps.check_expert(args.dumps, args.data_root, expert, sample)
    accuracy = alignment["accuracy"]
    if alignment["problems"] or accuracy is None or accuracy < MIN_ACCURACY:
        print(f"STOP: the alignment test failed on {len(sample)} sample frames: {len(alignment['problems'])} problems; "
              "the most likely class equals the label for "
              + ("no labelled point" if accuracy is None else f"{100 * accuracy:.1f}% of the labelled points")
              + f" (required {100 * MIN_ACCURACY:.0f}%). Nothing was uploaded. scripts/check_dumps.py shows the details.")
        return 1
    print(f"alignment test on {len(sample)} sample frames: passed, the most likely class equals the label for "
          f"{100 * accuracy:.1f}% of {alignment['scored_points']:,} labelled points", flush=True)

    in_repo: set[str] = set()
    if upload:
        found = hf_store.check("outputs", write=True)
        in_repo = set(hf_store.listing("outputs"))
        print(f"outputs repo: {found['repo']} (private, writable), {len(in_repo)} files", flush=True)
        if f"{expert}/source.json" in in_repo:
            theirs = json.loads(hf_store.download("outputs", f"{expert}/source.json", args.out / "_repo")
                                .read_text(encoding="utf-8"))
            if theirs["checkpoint_sha256"] != source["checkpoint_sha256"]:
                print(f"STOP: the repo holds {expert} outputs of another checkpoint (epoch {theirs.get('epoch')}, "
                      f"{theirs['checkpoint_sha256'][:12]}); these are from {source['checkpoint_sha256'][:12]}. "
                      f"Outputs of two checkpoints are never mixed: delete the folder {expert}/ in the repo first.")
                return 1
        else:
            hf_store.upload("outputs", {f"{expert}/source.json": source_file})  # first: no shard without its source
    print(f"{expert} outputs of checkpoint {source['checkpoint_sha256'][:12]}, epoch {source.get('epoch')}: "
          f"{len(frames)} frames of {args.roles}", flush=True)

    todo = [(seq, k, numbers) for seq in dump_store.sequences(args.roles) for k, numbers in dump_store.shard_plan(seq)]
    started = time.time()
    done, skipped, upload_seconds, upload_bytes = [], 0, 0.0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seq, k, numbers in todo:
            name = dump_store.shard_name(expert, seq, k)
            path, side_name = args.out / name, Path(name).with_suffix(".json").as_posix()
            side = args.out / side_name
            if side_name in in_repo or (not upload and path.exists() and side.exists()
                                        and json.loads(side.read_text(encoding="utf-8"))["sha256"] == compact.sha256_of(path)):
                skipped += 1
                continue
            description = pack_shard(pool, args.dumps, args.data_root, expert, seq, k, numbers, path, source)
            write_json(side, description)
            line = (f"  seq {seq:02d} shard {k:03d}: frames {numbers.start} to {numbers.stop - 1}, "
                    f"{description['points']:,} points, {description['bytes'] / MB:.0f} MB")
            if upload:
                t0 = time.time()
                # one commit: the .json, which marks the shard as done, can never be there without its shard
                hf_store.upload("outputs", {name: path, side_name: side})
                upload_seconds += time.time() - t0
                upload_bytes += description["bytes"]
                line += f", uploaded in {time.time() - t0:.1f} s"
                if not args.keep_shards:
                    path.unlink()
            done.append(description)
            print(line, flush=True)

    # ---------------------------------------------------------------- manifest and report
    descriptions = {d["file"]: d for d in done}
    if upload:
        for remote in sorted(f for f in set(hf_store.listing("outputs"))
                             if f.startswith(f"{expert}/seq") and f.endswith(".json")):
            if Path(remote).with_suffix(".npz").as_posix() not in descriptions:
                descriptions[Path(remote).with_suffix(".npz").as_posix()] = json.loads(
                    hf_store.download("outputs", remote, args.out / "_repo").read_text(encoding="utf-8"))
    else:
        for side in sorted((args.out / expert).glob("seq*/shard*.json")):
            descriptions.setdefault(side.with_suffix(".npz").relative_to(args.out).as_posix(),
                                    json.loads(side.read_text(encoding="utf-8")))
    manifest = dump_store.build_manifest(expert, source, list(descriptions.values()))
    write_json(args.out / expert / "manifest.json", manifest)
    if upload:
        hf_store.upload("outputs", {f"{expert}/manifest.json": args.out / expert / "manifest.json"})

    seconds = time.time() - started
    report = {
        "expert": expert, "roles": args.roles, "source": source, "shards_packed": len(done), "shards_skipped": skipped,
        "frames": sum(d["frames"] for d in done), "points": sum(d["points"] for d in done),
        "bytes": sum(d["bytes"] for d in done),
        "max_row_sum_error": max((d["max_row_sum_error"] for d in done), default=None),
        "upload_seconds": round(upload_seconds, 1), "uploaded_bytes": upload_bytes, "seconds": round(seconds, 1),
        "uploaded": upload, "roles_complete": manifest["roles_complete"],
        "in_store": {"shards": len(manifest["shards"]), "frames": sum(s["frames"] for s in manifest["sequences"].values()),
                     "bytes": sum(s["bytes"] for s in manifest["sequences"].values())},
    }
    write_json(results_dir("dumps") / f"pack_{expert}.json", report)

    print(f"\n=== pack report: {expert} ===")
    print(f"packed {len(done)} shards ({skipped} already there, skipped): {report['frames']} frames, "
          f"{report['points']:,} points, {seconds:.0f} s in total")
    if done:
        print(f"size {report['bytes'] / 1e9:.2f} GB ({report['bytes'] / report['points']:.1f} bytes per point)")
        print(f"every frame: one row per point of its scan, float16, finite, rows are distributions "
              f"(largest row-sum error {report['max_row_sum_error']:.2e}); every shard read back identical")
    if upload and upload_seconds:
        print(f"uploaded {upload_bytes / 1e9:.2f} GB in {upload_seconds:.0f} s ({upload_bytes / MB / upload_seconds:.0f} MB/s)")
    where = "in the outputs repo" if upload else f"under {args.out} (NOT uploaded)"
    print(f"{where} now: {report['in_store']['shards']} shards, {report['in_store']['frames']} frames, "
          f"{report['in_store']['bytes'] / 1e9:.2f} GB; "
          + ", ".join(f"{role} {'complete' if ok else 'NOT complete'}" for role, ok in manifest["roles_complete"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
