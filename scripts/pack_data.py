"""Pack SemanticKITTI into the compact format and upload it (docs/PLAN.md §12).

    python scripts/pack_data.py --sequences 4 --keep-originals /tmp/originals    # the pilot
    python scripts/pack_data.py                                                   # sequences 00-10

For every shard (up to 500 consecutive frames of one sequence) the script

  1. reads the scans from the Velodyne zip with HTTP range requests (only the bytes
     of the wanted frames travel) and the labels from the label zip;
  2. converts each frame to the compact format (protocol/compact.py) and checks it
     against its original: point count, rounding error, labels;
  3. writes the shard, reads it back and compares it with what was written;
  4. uploads the shard and a small .json description of it to the private data repo.

A shard whose .json is already in the repo is skipped, so the script is safe to
repeat and resumes where it stopped. At the end it uploads manifest.json, the list
of every shard in the repo.

The Velodyne link is read from the KITTI_VELODYNE_URL environment variable (or the
git-ignored .env) and is never printed. Writes results/data/pack_report.json.
"""
from __future__ import annotations

import argparse
import datetime
import http.client
import json
import os
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import compact, splits  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import load_dotenv, results_dir, run_masked, write_json  # noqa: E402
from scripts.check_zips import LABELS_URL, SCAN_RE, open_zip  # noqa: E402

SCAN = "dataset/sequences/{:02d}/velodyne/{:06d}.bin"
LABEL = "dataset/sequences/{:02d}/labels/{:06d}.label"
MB = 1e6


class Source:
    """The two source zips. Every thread keeps its own open handles."""

    def __init__(self, velodyne: str, labels: Path):
        self.velodyne, self.labels = velodyne, labels
        self.local = threading.local()

    def zips(self) -> tuple[zipfile.ZipFile, zipfile.ZipFile]:
        if not hasattr(self.local, "zips"):
            self.local.zips = (open_zip(self.velodyne), zipfile.ZipFile(self.labels))
        return self.local.zips

    def read(self, sequence: int, frame: int) -> tuple[bytes, bytes]:
        """(.bin bytes, .label bytes) of one frame. zipfile checks each file's CRC-32 while reading."""
        for attempt in range(1, 5):
            try:
                scans, labels = self.zips()
                return scans.read(SCAN.format(sequence, frame)), labels.read(LABEL.format(sequence, frame))
            except KeyError:
                raise  # the frame is not in the zip; trying again does not help
            except Exception as err:  # noqa: BLE001 - network errors come in many types
                if attempt == 4:
                    raise
                print(f"  read of {sequence:02d}/{frame:06d} failed ({type(err).__name__}); trying again", flush=True)
                del self.local.zips
                time.sleep(5 * attempt)


def fetch_labels(source: str, folder: Path, attempts: int = 6, timeout: float = 60) -> Path:
    """The label zip as a local file: a given path, or one download of the 179 MB zip.

    The download took 12 minutes on molab (13 Nov). So a connection that stalls for `timeout`
    seconds or breaks is opened again, and the download continues where it stopped.
    """
    if not source.startswith(("http://", "https://")):
        return Path(source)
    target = folder / "data_odometry_labels.zip"
    if target.exists() and zipfile.is_zipfile(target):
        return target
    folder.mkdir(parents=True, exist_ok=True)
    part = Path(str(target) + ".part")
    print("label zip: downloading (179 MB; this server is slow, it took 12 minutes on molab on 13 Nov) ...", flush=True)
    start = shown = time.time()
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        total, problem, code = None, "the connection closed early", None
        try:
            request = urllib.request.Request(source, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if have and response.status != 206:  # the server ignored the Range header: start from the beginning
                    have = 0
                length = response.headers.get("Content-Length")
                total = have + int(length) if length else None
                with open(part, "ab" if have else "wb") as f:
                    while chunk := response.read(2**20):
                        f.write(chunk)
                        if time.time() - shown > 60:
                            shown = time.time()
                            print(f"label zip: {f.tell() / MB:.0f} MB after {shown - start:.0f} s", flush=True)
        except (OSError, http.client.HTTPException) as err:  # includes timeouts and HTTP errors
            code = getattr(err, "code", None)
            problem = f"{type(err).__name__} {code or ''}".strip()
        size = part.stat().st_size if part.exists() else 0
        if size and total in (None, size) and zipfile.is_zipfile(part):
            break
        if size and (total == size or code == 416):  # all bytes are there but it is not a zip file: start from zero
            problem = "the downloaded file is not a zip file"
            part.unlink()
        if attempt == attempts:
            raise RuntimeError(f"label zip: download failed {attempts} times, last problem: {problem}")
        print(f"label zip: {problem} at {size / MB:.0f} MB; continuing (attempt {attempt + 1} of {attempts})", flush=True)
        time.sleep(5 * attempt)
    os.replace(part, target)
    print(f"label zip: {target.stat().st_size / MB:.0f} MB downloaded in {time.time() - start:.0f} s", flush=True)
    return target


def encode_frames(source: Source, sequence: int, frames: list[int], originals: Path | None) -> list[dict]:
    """Read and encode consecutive frames. Runs in a worker thread."""
    out = []
    for frame in frames:
        scan_bytes, label_bytes = source.read(sequence, frame)
        if len(scan_bytes) % 16 or len(scan_bytes) // 4 != len(label_bytes):
            raise compact.CompactError(f"{sequence:02d}/{frame:06d}: {len(scan_bytes)} scan bytes do not match "
                                       f"{len(label_bytes)} label bytes")
        points = np.frombuffer(scan_bytes, dtype="<f4").reshape(-1, 4)
        try:
            xyz, intensity, label, errors = compact.encode_frame(points, np.frombuffer(label_bytes, dtype="<u4"))
        except compact.CompactError as err:
            raise compact.CompactError(f"{sequence:02d}/{frame:06d}: {err}") from None
        if originals is not None:
            for kind, suffix, data in (("velodyne", "bin", scan_bytes), ("labels", "label", label_bytes)):
                path = originals / "dataset" / "sequences" / f"{sequence:02d}" / kind / f"{frame:06d}.{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        out.append({"arrays": (xyz, intensity, label), "errors": errors, "source_bytes": len(scan_bytes)})
    return out


def pack_shard(source: Source, pool: ThreadPoolExecutor, workers: int, sequence: int, shard: int, frames: range,
               path: Path, originals: Path | None, partial: bool) -> dict:
    """Build, check and write one shard. Returns its description (the content of its .json)."""
    start = time.time()
    chunks = [chunk.tolist() for chunk in np.array_split(np.arange(frames.start, frames.stop), workers) if len(chunk)]
    encoded = [frame for part in pool.map(lambda chunk: encode_frames(source, sequence, chunk, originals), chunks)
               for frame in part]
    read_seconds = time.time() - start

    arrays = [e["arrays"] for e in encoded]
    compact.write_shard(path, sequence, frames, arrays)
    written = compact.read_shard(path)  # read back: the file on disk must equal what was encoded
    same = (np.array_equal(written["frames"], np.arange(frames.start, frames.stop))
            and np.array_equal(written["points"], [len(a[0]) for a in arrays])
            and all(np.array_equal(written[key], np.concatenate([a[i] for a in arrays]))
                    for i, key in enumerate(("xyz", "intensity", "label"))))
    if not same or int(written["sequence"]) != sequence:
        raise compact.CompactError(f"{path}: the shard read back differs from what was written")

    return {
        "format_version": compact.FORMAT_VERSION, "file": compact.shard_name(sequence, shard),
        "sequence": sequence, "shard": shard, "first_frame": frames.start, "frames": len(frames),
        "points": int(written["offsets"][-1]), "points_per_frame": written["points"].tolist(),
        "label_points": np.bincount(written["label"], minlength=compact.NUM_MAPPED).tolist(),
        "max_xyz_error_cm": 100 * max(e["errors"]["xyz_m"] for e in encoded),
        "max_intensity_error": max(e["errors"]["intensity"] for e in encoded),
        "bytes": path.stat().st_size, "sha256": compact.sha256_of(path),
        "source_scan_bytes": sum(e["source_bytes"] for e in encoded),
        "read_and_convert_seconds": round(read_seconds, 2), "partial": partial,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def build_manifest(descriptions: list[dict]) -> dict:
    """The list of all shards in the repo, with totals per sequence."""
    expected = splits.frames_per_sequence()
    sequences = {}
    for seq in sorted({d["sequence"] for d in descriptions}):
        mine = sorted((d for d in descriptions if d["sequence"] == seq), key=lambda d: d["shard"])
        frames = sum(d["frames"] for d in mine)
        sequences[f"{seq:02d}"] = {"shards": len(mine), "frames": frames, "points": sum(d["points"] for d in mine),
                                   "complete": frames == expected[seq] and not any(d["partial"] for d in mine),
                                   "label_points": np.sum([d["label_points"] for d in mine], axis=0).tolist()}
    return {
        "format_version": compact.FORMAT_VERSION, "frames_per_shard": compact.FRAMES_PER_SHARD,
        "sequences": sequences,
        "complete": sorted(sequences) == [f"{s:02d}" for s in expected] and all(s["complete"] for s in sequences.values()),
        "shards": sorted(descriptions, key=lambda d: (d["sequence"], d["shard"])),
    }


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", type=int, nargs="*", default=sorted(splits.frames_per_sequence()),
                        help="sequences to pack (default: 00-10)")
    parser.add_argument("--out", type=Path, default=Path("/tmp/compact"), help="local folder for shards")
    parser.add_argument("--velodyne", default=os.environ.get("KITTI_VELODYNE_URL"),
                        help="URL or path of data_odometry_velodyne.zip (default: $KITTI_VELODYNE_URL)")
    parser.add_argument("--labels", default=LABELS_URL, help="URL or path of data_odometry_labels.zip")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the Velodyne zip")
    parser.add_argument("--no-upload", action="store_true", help="write the shards locally only")
    parser.add_argument("--keep-shards", action="store_true", help="keep the local shard files after the upload")
    parser.add_argument("--keep-originals", type=Path, metavar="DIR",
                        help="also save the original .bin and .label files here, for restore_data.py --compare-with")
    parser.add_argument("--first-frames", type=int, metavar="N",
                        help="smoke test: only the first N frames of each sequence; never uploaded")
    parser.add_argument("--force", action="store_true", help="pack shards again even if they are already done")
    args = parser.parse_args()
    if not args.velodyne:
        parser.error("set KITTI_VELODYNE_URL (or pass --velodyne)")
    unknown = sorted(set(args.sequences) - set(splits.frames_per_sequence()))
    if unknown:
        parser.error(f"not labelled sequences of the protocol: {unknown}")
    partial = args.first_frames is not None
    upload = not (args.no_upload or partial)

    in_repo: set[str] = set()
    if upload:
        found = hf_store.check("data", write=True)
        in_repo = set(hf_store.listing("data"))
        print(f"data repo: {found['repo']} (private, writable), {len(in_repo)} files", flush=True)

    source = Source(args.velodyne, fetch_labels(args.labels, args.out / "_source"))
    todo = [(seq, k, frames) for seq in sorted(args.sequences) for k, frames in compact.shard_plan(seq, args.first_frames)]
    print(f"{len(todo)} shards to look at, sequences {[f'{s:02d}' for s in sorted(args.sequences)]}"
          + (f", first {args.first_frames} frames only (smoke test, no upload)" if partial else ""), flush=True)

    started = time.time()
    done, skipped, upload_seconds, upload_bytes = [], 0, 0.0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for seq, k, frames in todo:
            name = compact.shard_name(seq, k)
            path, side = args.out / name, (args.out / name).with_suffix(".json")
            if not args.force and (Path(name).with_suffix(".json").as_posix() in in_repo
                                   or (not upload and path.exists() and side.exists()
                                       and json.loads(side.read_text())["sha256"] == compact.sha256_of(path))):
                skipped += 1
                note = ""
                if args.keep_originals and not all(
                        (args.keep_originals / SCAN.format(seq, f)).exists() for f in frames):
                    chunks = [c.tolist() for c in np.array_split(np.arange(frames.start, frames.stop), args.workers) if len(c)]
                    list(pool.map(lambda c: encode_frames(source, seq, c, args.keep_originals), chunks))
                    note = "; its original files were fetched again"
                print(f"seq {seq:02d} shard {k:03d}: already done, skipped{note}", flush=True)
                continue
            description = pack_shard(source, pool, args.workers, seq, k, frames, path, args.keep_originals, partial)
            write_json(side, description)
            line = (f"seq {seq:02d} shard {k:03d}: {description['frames']} frames, {description['points']:,} points | "
                    f"read+convert {description['source_scan_bytes'] / MB:.0f} MB in "
                    f"{description['read_and_convert_seconds']:.1f} s "
                    f"({description['source_scan_bytes'] / MB / description['read_and_convert_seconds']:.0f} MB/s) | "
                    f"max xyz error {description['max_xyz_error_cm']:.4f} cm")
            if upload:
                t0 = time.time()
                # one commit: the .json, which marks the shard as done, can never be there without its shard
                hf_store.upload("data", {name: path, Path(name).with_suffix(".json").as_posix(): side})
                upload_seconds += time.time() - t0
                upload_bytes += description["bytes"]
                line += f" | uploaded {description['bytes'] / MB:.0f} MB in {time.time() - t0:.1f} s"
                if not args.keep_shards:
                    path.unlink()
            done.append(description)
            print(line, flush=True)

    # ---------------------------------------------------------------- manifest and report
    descriptions = {d["file"]: d for d in done}
    if upload:
        for remote in sorted(f for f in set(hf_store.listing("data")) if f.startswith("seq") and f.endswith(".json")):
            if Path(remote).with_suffix(".npz").as_posix() not in descriptions:
                descriptions[Path(remote).with_suffix(".npz").as_posix()] = json.loads(
                    hf_store.download("data", remote, args.out / "_repo").read_text(encoding="utf-8"))
    else:
        for side in sorted(args.out.glob("seq*/shard*.json")):
            descriptions.setdefault(side.with_suffix(".npz").relative_to(args.out).as_posix(),
                                    json.loads(side.read_text(encoding="utf-8")))
    manifest = build_manifest(list(descriptions.values()))
    write_json(args.out / "manifest.json", manifest)
    if upload:
        hf_store.upload("data", {"manifest.json": args.out / "manifest.json"})

    seconds = time.time() - started
    read_bytes = sum(d["source_scan_bytes"] for d in done)
    read_seconds = sum(d["read_and_convert_seconds"] for d in done)
    report = {
        "sequences": sorted(args.sequences), "shards_packed": len(done), "shards_skipped": skipped,
        "frames": sum(d["frames"] for d in done), "points": sum(d["points"] for d in done),
        "source_scan_bytes": read_bytes, "compact_bytes": sum(d["bytes"] for d in done),
        "max_xyz_error_cm": max((d["max_xyz_error_cm"] for d in done), default=None),
        "max_intensity_error": max((d["max_intensity_error"] for d in done), default=None),
        "label_points": np.sum([d["label_points"] for d in done], axis=0).tolist() if done else None,
        "read_and_convert_seconds": round(read_seconds, 1), "upload_seconds": round(upload_seconds, 1),
        "uploaded_bytes": upload_bytes, "seconds": round(seconds, 1), "workers": args.workers,
        "uploaded": upload, "partial": partial,
        "manifest": {"sequences": manifest["sequences"], "complete": manifest["complete"]},
    }
    write_json(results_dir("data") / "pack_report.json", report)

    print("\n=== pack report ===")
    print(f"packed {len(done)} shards ({skipped} skipped): {report['frames']} frames, {report['points']:,} points, "
          f"{seconds:.0f} s in total")
    if done:
        print(f"source scans {read_bytes / 1e9:.2f} GB -> compact {report['compact_bytes'] / 1e9:.2f} GB "
              f"({report['compact_bytes'] / report['points']:.2f} bytes per point)")
        print(f"largest rounding error: xyz {report['max_xyz_error_cm']:.4f} cm (bound 0.5), "
              f"intensity {report['max_intensity_error']:.5f} (bound {compact.MAX_INTENSITY_ERROR:.5f})")
        print(f"every frame: point count equal to the original, labels mapped with learning_map, "
              f"shard read back identical")
        print(f"points per mapped label (0 = unlabeled): {report['label_points']}")
        print(f"read+convert: {read_bytes / MB / read_seconds:.0f} MB/s of source with {args.workers} readers")
        everything = sum(info.file_size for info in source.zips()[0].infolist()
                         if (m := SCAN_RE.match(info.filename)) and int(m.group(1)) in splits.frames_per_sequence())
        estimate = (f"estimate for all of 00-10 at these rates: read+convert {everything / 1e9:.1f} GB in "
                    f"{everything / (read_bytes / read_seconds) / 60:.0f} min")
        if upload and upload_seconds:
            print(f"upload: {upload_bytes / MB / upload_seconds:.0f} MB/s")
            compact_total = everything / read_bytes * report["compact_bytes"]
            estimate += f", upload {compact_total / 1e9:.1f} GB in {compact_total / (upload_bytes / upload_seconds) / 60:.0f} min"
        print(estimate + " (an estimate from this run, not a measurement)")
    print(f"\n=== manifest: what is in {'the repo' if upload else args.out} now ===")
    for seq, info in manifest["sequences"].items():
        print(f"seq {seq}: {info['shards']} shards, {info['frames']} frames, {info['points']:,} points, "
              f"{'complete' if info['complete'] else 'NOT complete'} | points per mapped label: {info['label_points']}")
    print(f"total: {sum(s['frames'] for s in manifest['sequences'].values())} frames, "
          f"{sum(s['points'] for s in manifest['sequences'].values()):,} points")
    print(f"all of 00-10 there: {manifest['complete']}")
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
