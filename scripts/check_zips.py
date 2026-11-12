"""Day-1 check (a): confirm the layout of the two source zips without downloading them.

Only each zip's table of contents is read (a few MB at the end of the file, fetched
with HTTP range requests). From it the script checks that

  - scans are at   dataset/sequences/SS/velodyne/NNNNNN.bin
    and labels at  dataset/sequences/SS/labels/NNNNNN.label,
  - sequences 00-10 hold exactly the frame counts of the data protocol (PLAN §4),
  - scan numbers run 000000..n-1 with no gap,
  - every label file has exactly one entry per point of its scan.

    python scripts/check_zips.py --labels data/raw/labels_zip/data_odometry_labels.zip

The Velodyne link is read from the KITTI_VELODYNE_URL environment variable (or the
git-ignored .env). It is never printed or written to the output.
Writes results/day1/zip_listing.json.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import splits  # noqa: E402
from scripts._common import load_dotenv, results_dir, write_json  # noqa: E402

LABELS_URL = "http://www.semantic-kitti.org/assets/data_odometry_labels.zip"
SCAN_RE = re.compile(r"^dataset/sequences/(\d{2})/velodyne/(\d{6})\.bin$")
LABEL_RE = re.compile(r"^dataset/sequences/(\d{2})/labels/(\d{6})\.label$")
LABELLED = range(11)  # sequences 00-10
GB = 1e9


def open_zip(source: str) -> zipfile.ZipFile:
    """Open a local zip, or a remote one through HTTP range requests."""
    if source.startswith(("http://", "https://")):
        import fsspec

        return zipfile.ZipFile(fsspec.open(source, "rb", block_size=8 * 2**20).open())
    return zipfile.ZipFile(source)


def read_listing(zf: zipfile.ZipFile, pattern: re.Pattern) -> dict:
    """Group the zip's files by sequence -> {scan number: uncompressed size}."""
    sizes: dict[int, dict[int, int]] = {}
    packed: Counter = Counter()
    methods: Counter = Counter()
    other: list[str] = []
    for info in zf.infolist():
        if info.is_dir():
            continue
        m = pattern.match(info.filename)
        if m is None:
            other.append(info.filename)
            continue
        seq, idx = int(m.group(1)), int(m.group(2))
        sizes.setdefault(seq, {})[idx] = info.file_size
        packed[seq] += info.compress_size
        methods[info.compress_type] += 1
    return {"sizes": sizes, "packed": packed, "methods": methods, "other": other}


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--velodyne", default=os.environ.get("KITTI_VELODYNE_URL"),
                        help="URL or path of data_odometry_velodyne.zip (default: $KITTI_VELODYNE_URL)")
    parser.add_argument("--labels", default=LABELS_URL, help="URL or path of data_odometry_labels.zip")
    args = parser.parse_args()
    if not args.velodyne:
        parser.error("set KITTI_VELODYNE_URL (or pass --velodyne)")

    problems: list[str] = []
    scans = read_listing(open_zip(args.velodyne), SCAN_RE)
    labels = read_listing(open_zip(args.labels), LABEL_RE)
    expected = splits.frames_per_sequence()

    for name, listing, seqs_expected in (("velodyne zip", scans, set(range(22))), ("label zip", labels, set(LABELLED))):
        found = set(listing["sizes"])
        n_files = sum(len(v) for v in listing["sizes"].values())
        print(f"{name}: {n_files} files in sequences {min(found):02d}-{max(found):02d}, "
              f"{len(listing['other'])} other files, compression methods {dict(listing['methods'])}")
        if found != seqs_expected:
            problems.append(f"{name}: sequences found {sorted(found)}, expected {sorted(seqs_expected)}")
    other_kinds = Counter(re.sub(r"\d{2}/", "SS/", name) for name in labels["other"] + scans["other"])
    for kind, n in other_kinds.most_common(10):
        print(f"  other file: {kind}  x{n}")

    print("\nseq  frames  plan  scans=labels  points/frame min / mean / max   points        scan zip GB")
    per_seq = {}
    for seq in LABELLED:
        s, l = scans["sizes"].get(seq, {}), labels["sizes"].get(seq, {})
        n = expected[seq]
        if len(s) != n:
            problems.append(f"seq {seq:02d}: {len(s)} scans, protocol says {n}")
        if len(l) != n:
            problems.append(f"seq {seq:02d}: {len(l)} labels, protocol says {n}")
        if sorted(s) != list(range(len(s))) or sorted(l) != list(range(len(l))):
            problems.append(f"seq {seq:02d}: scan numbers are not 000000..n-1")
        mismatched = [i for i in s if i not in l or s[i] % 16 or s[i] // 16 * 4 != l[i]]
        if mismatched or set(l) - set(s):
            problems.append(f"seq {seq:02d}: {len(mismatched)} scans without a label of matching point count")
        points = [s[i] // 16 for i in sorted(s)]
        per_seq[seq] = {
            "frames": len(s),
            "points": sum(points),
            "points_per_frame": points,
            "scan_zip_bytes": scans["packed"][seq],
            "label_zip_bytes": labels["packed"][seq],
        }
        print(f"{seq:02d}   {len(s):6d}  {n:4d}  {'yes' if not mismatched else 'NO ':3s}           "
              f"{min(points):7d} / {sum(points) / len(points):8.0f} / {max(points):7d}   {sum(points):13,d}  "
              f"{scans['packed'][seq] / GB:6.2f}")

    frames = sum(v["frames"] for v in per_seq.values())
    points = sum(v["points"] for v in per_seq.values())
    need = sum(v["scan_zip_bytes"] for v in per_seq.values())
    whole = sum(scans["packed"].values())
    hidden_frames = sum(len(v) for seq, v in scans["sizes"].items() if seq not in LABELLED)
    print(f"\nsequences 00-10: {frames} frames, {points:,} points")
    print(f"bytes to read from the velodyne zip for 00-10: {need / GB:.2f} GB of {whole / GB:.2f} GB "
          f"({hidden_frames} frames of 11-21 are skipped)")
    print(f"compact format at 8 bytes per point: {points * 8 / GB:.2f} GB before compression")

    summary = {
        "velodyne_zip": Path(args.velodyne.split("?")[0]).name,  # file name only, never the link
        "labels_zip": Path(args.labels.split("?")[0]).name,
        "frames_00_10": frames,
        "points_00_10": points,
        "velodyne_zip_bytes_00_10": need,
        "velodyne_zip_bytes_all": whole,
        "hidden_test_frames_in_zip": hidden_frames,
        "compact_bytes_at_8_per_point": points * 8,
        "other_files": dict(other_kinds),
        "per_sequence": {f"{k:02d}": v for k, v in per_seq.items()},
        "problems": problems,
    }
    out = results_dir("day1") / "zip_listing.json"
    write_json(out, summary)
    print(f"\nwrote {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        return 1
    print("check (a): OK. Paths, frame counts and scan/label point counts all match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
