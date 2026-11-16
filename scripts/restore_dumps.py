"""Bring stored expert outputs back from the private outputs repo (docs/PLAN.md §5.3).

    python scripts/restore_dumps.py --experts spunet cenet                 # router_train and router_dev
    python scripts/restore_dumps.py --experts spunet --roles router_dev --compare-with /tmp/dumps --no-write

Downloads the shards written by scripts/pack_dumps.py, checks each against the
sha256 in the expert's manifest, and writes the per-frame files of protocol/dumps.py

    <out>/<expert>/sequences/SS/NNNNNN.npy            float16 (N, 19), bit for bit as stored
    <out>/<expert>/sequences/SS/NNNNNN.<extra>.npy    CENet: lost_pixel

and <out>/<expert>/source.json, which names the checkpoint the outputs were made
with. Then it checks the files on disk against the point counts in the manifest.

--compare-with compares every frame of the repo's copy, bit for bit, with per-frame
files in another folder (the outputs on the machine that packed them). With
--no-write nothing is written, so the comparison needs no second copy on the disk.

Safe to repeat: a shard that is already restored is skipped. Downloaded shards are
deleted once used. Needs no GPU. Writes results/dumps/restore_<expert>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import compact, dump_store, dumps  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402


def stored(expert: str, checkpoint_sha256: str, roles) -> bool:
    """True if the outputs repo holds the outputs of this checkpoint for every frame of `roles`."""
    if f"{expert}/manifest.json" not in set(hf_store.listing("outputs")):
        return False
    with tempfile.TemporaryDirectory() as folder:
        manifest = json.loads(hf_store.download("outputs", f"{expert}/manifest.json", Path(folder))
                              .read_text(encoding="utf-8"))
    return (manifest["source"].get("checkpoint_sha256") == checkpoint_sha256
            and all(manifest["roles_complete"].get(role, False) for role in roles))


def same_file(stored: np.ndarray, path: Path) -> bool:
    if not path.exists():
        return False
    other = np.load(path)
    return other.dtype == stored.dtype and np.array_equal(other, stored)


def restore_shard(description: dict, expert: str, out: Path, local_shards: Path | None, keep: bool, write: bool,
                  compare_with: Path | None) -> dict:
    """Restore and/or compare one shard. Runs in a worker thread. Returns timing and comparison numbers."""
    sequence, name = description["sequence"], description["file"]
    marker = out / expert / "sequences" / f"{sequence:02d}" / f".shard{description['shard']:03d}.restored"
    if (write and compare_with is None and marker.exists()
            and marker.read_text(encoding="utf-8").strip() == description["sha256"]):
        return {"file": name, "skipped": True}

    start = time.time()
    path = local_shards / name if local_shards else hf_store.download("outputs", name, out / "_shards")
    if compact.sha256_of(path) != description["sha256"]:
        raise dump_store.StoreError(f"{name}: sha256 differs from the manifest (damaged download or wrong file)")
    shard = dump_store.read_shard(path)
    numbers = list(range(description["first_frame"], description["first_frame"] + description["frames"]))
    if (int(shard["sequence"]) != sequence or shard["frames"].tolist() != numbers
            or shard["points"].tolist() != description["points_per_frame"]
            or dump_store.extra_names(shard) != sorted(dumps.EXTRAS[expert])):
        raise dump_store.StoreError(f"{name}: frames, point counts or extra arrays differ from the manifest")

    compared = different = 0
    for index, frame in enumerate(numbers):
        logp, extras = dump_store.frame_of(shard, index)
        if compare_with is not None:
            compared += 1
            different += not (same_file(logp, dumps.frame_path(compare_with, expert, sequence, frame))
                              and all(same_file(values, dumps.frame_path(compare_with, expert, sequence, frame, extra=key))
                                      for key, values in extras.items()))
        if write:
            dumps.write_stored(out, expert, sequence, frame, logp, extras)
    if write:
        marker.write_text(description["sha256"], encoding="utf-8")
    if not local_shards and not keep:
        path.unlink()
    return {"file": name, "skipped": False, "seconds": time.time() - start, "frames": len(numbers),
            "bytes": description["bytes"], "compared": compared, "different": different}


def check_on_disk(out: Path, expert: str, descriptions: list[dict]) -> list[str]:
    """Problems with the restored files (empty list = fine): every frame present with the manifest's point count."""
    missing, wrong = [], []
    for d in descriptions:
        for offset, points in enumerate(d["points_per_frame"]):
            frame = d["first_frame"] + offset
            for extra in (None, *dumps.EXTRAS[expert]):
                path = dumps.frame_path(out, expert, d["sequence"], frame, extra=extra)
                if not path.exists():
                    missing.append(path)
                    continue
                array = np.load(path, mmap_mode="r")
                expected = (points, dumps.NUM_CLASSES) if extra is None else (points,)
                if array.shape != expected or (extra is None and array.dtype != np.float16):
                    wrong.append(path)
    problems = []
    if missing:
        problems.append(f"{len(missing)} files are missing, e.g. {missing[0]}")
    if wrong:
        problems.append(f"{len(wrong)} files have the wrong shape or type, e.g. {wrong[0]}")
    return problems


def restore_expert(expert: str, args, pool: ThreadPoolExecutor) -> bool:
    started = time.time()
    write = not args.no_write
    if args.shards:
        manifest = json.loads((args.shards / expert / "manifest.json").read_text(encoding="utf-8"))
    else:
        if f"{expert}/manifest.json" not in set(hf_store.listing("outputs")):
            print(f"STOP: the outputs repo has no manifest for {expert}. Store its outputs first (scripts/pack_dumps.py).")
            return False
        manifest = json.loads(hf_store.download("outputs", f"{expert}/manifest.json", args.out / "_shards")
                              .read_text(encoding="utf-8"))
    if manifest["format_version"] != dump_store.FORMAT_VERSION:
        raise dump_store.StoreError(f"{expert}: manifest format version {manifest['format_version']}")
    not_ready = [role for role in args.roles if not manifest["roles_complete"].get(role)]
    if not_ready:
        print(f"STOP: the stored {expert} outputs do not cover all of {not_ready} yet. Finish scripts/pack_dumps.py first.")
        return False
    source = manifest["source"]
    print(f"{expert}: outputs of checkpoint {source['checkpoint_sha256'][:12]}, epoch {source.get('epoch')}", flush=True)
    if write:
        refusal = dumps.claim(args.out, expert, source)
        if refusal:
            print("STOP: " + refusal)
            return False

    same_source = None
    if args.compare_with:
        other = args.compare_with / expert / "source.json"
        same_source = (other.exists() and json.loads(other.read_text(encoding="utf-8"))["checkpoint_sha256"]
                       == source["checkpoint_sha256"])
    wanted = set(dump_store.sequences(args.roles))
    todo = [d for d in manifest["shards"] if d["sequence"] in wanted]
    print(f"  {len(todo)} shards, {sum(d['frames'] for d in todo)} frames, {sum(d['points'] for d in todo):,} points, "
          f"{sum(d['bytes'] for d in todo) / 1e9:.2f} GB", flush=True)
    results = list(pool.map(lambda d: restore_shard(d, expert, args.out, args.shards, args.keep_shards, write,
                                                    args.compare_with), todo))
    used = [r for r in results if not r["skipped"]]
    problems = check_on_disk(args.out, expert, todo) if write else []
    seconds = time.time() - started
    compared, different = sum(r["compared"] for r in used), sum(r["different"] for r in used)
    report = {
        "expert": expert, "roles": args.roles, "source": source, "shards": len(todo), "shards_used_now": len(used),
        "frames": sum(d["frames"] for d in todo), "points": sum(d["points"] for d in todo),
        "bytes": sum(d["bytes"] for d in todo), "downloaded_bytes": 0 if args.shards else sum(r["bytes"] for r in used),
        "written": write, "seconds": round(seconds, 1), "problems": problems,
        "compared_frames": compared if args.compare_with else None,
        "different_frames": different if args.compare_with else None, "same_checkpoint_as_compared": same_source,
    }
    ok = not problems
    print(f"  {len(used)} of {len(todo)} shards used now ({len(todo) - len(used)} already restored), {seconds:.0f} s"
          + (f"; downloaded {report['downloaded_bytes'] / 1e9:.2f} GB" if report["downloaded_bytes"] else ""))
    if write:
        print("  files on disk: " + ("every frame present with the point count of the manifest" if not problems
                                     else "PROBLEMS:\n    " + "\n    ".join(problems)))
    else:
        print("  nothing written (--no-write)")
    if args.compare_with:
        passed = bool(same_source) and compared == report["frames"] and different == 0
        report["comparison_passed"] = passed
        ok = ok and passed
        print(f"  compared with {args.compare_with / expert}: {compared} frames, {different} differ"
              + ("" if same_source else "; that folder's source.json is missing or names another checkpoint"))
        print("  comparison:", "PASSED, the stored copy is bit for bit the same" if passed else "FAILED")
    write_json(results_dir("dumps") / f"restore_{expert}.json", report)
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experts", nargs="+", required=True, choices=dumps.EXPERTS)
    parser.add_argument("--roles", nargs="+", default=list(dump_store.ROLES), choices=dump_store.ROLES)
    parser.add_argument("--out", type=Path, default=Path("/tmp/dumps"), help="outputs go to <out>/<expert>/sequences/...")
    parser.add_argument("--shards", type=Path, metavar="DIR",
                        help="read shards and manifests from this local folder instead of the outputs repo")
    parser.add_argument("--compare-with", type=Path, metavar="DIR",
                        help="compare every stored frame with the per-frame files under DIR/<expert>")
    parser.add_argument("--no-write", action="store_true", help="write no per-frame files (use with --compare-with)")
    parser.add_argument("--keep-shards", action="store_true", help="keep downloaded shards after using them")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.no_write and not args.compare_with:
        parser.error("--no-write does nothing without --compare-with")
    if args.compare_with and not args.no_write and args.compare_with.resolve() == args.out.resolve():
        parser.error("--compare-with and --out are the same folder; add --no-write to compare without writing")

    if not args.shards:
        found = hf_store.check("outputs", write=False)
        print(f"outputs repo: {found['repo']} (private)", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ok = [restore_expert(expert, args, pool) for expert in args.experts]
    print("restore:", "OK" if all(ok) else "FAILED")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
