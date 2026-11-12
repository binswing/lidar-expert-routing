"""Day-1 check (b): class counts per sequence and per role from the label zip.

For every frame of sequences 00-10 the script reads the labels, keeps the lower
16 bits (the semantic label), maps them to the 19 classes and counts points.
It flags every class that has no point in a role (PLAN §11, check b).

    python scripts/class_counts.py --labels data/raw/labels_zip/data_odometry_labels.zip

Writes results/day1/class_counts.json and results/day1/class_counts.md.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import splits  # noqa: E402
from scripts._common import REPO, results_dir, write_json  # noqa: E402

LABEL_RE = re.compile(r"^dataset/sequences/(\d{2})/labels/(\d{6})\.label$")
NUM_MAPPED = 20  # 0 = unlabeled, 1..19 = classes


def count_labels(zip_path, learning_map: dict[int, int], sequences, progress: bool = False):
    """Count points per sequence in a label zip.

    Returns (points, frames_with, raw_points, n_frames), each a dict keyed by sequence:
    points per mapped label (20), frames containing each mapped label (20),
    points per raw label (65536), and the number of label files.
    """
    lut = np.zeros(2**16, dtype=np.int64)
    lut[list(learning_map)] = list(learning_map.values())
    points = {s: np.zeros(NUM_MAPPED, dtype=np.int64) for s in sequences}
    frames_with = {s: np.zeros(NUM_MAPPED, dtype=np.int64) for s in sequences}
    raw_points = {s: np.zeros(2**16, dtype=np.int64) for s in sequences}
    n_frames = dict.fromkeys(sequences, 0)

    start = time.time()
    with zipfile.ZipFile(zip_path) as zf:
        members = sorted(n for n in zf.namelist() if LABEL_RE.match(n))
        for k, member in enumerate(members):
            seq = int(LABEL_RE.match(member).group(1))
            if seq not in points:
                continue
            # lower 16 bits = semantic label; upper 16 bits = instance id (not used)
            raw = np.frombuffer(zf.read(member), dtype="<u4") & 0xFFFF
            raw_hist = np.bincount(raw, minlength=2**16)
            mapped_hist = np.bincount(lut, weights=raw_hist, minlength=NUM_MAPPED).astype(np.int64)[:NUM_MAPPED]
            raw_points[seq] += raw_hist
            points[seq] += mapped_hist
            frames_with[seq] += mapped_hist > 0
            n_frames[seq] += 1
            if progress and (k + 1) % 4000 == 0:
                print(f"  {k + 1}/{len(members)} frames, {time.time() - start:.0f} s", flush=True)
    return points, frames_with, raw_points, n_frames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, help="path of data_odometry_labels.zip")
    args = parser.parse_args()

    classes = yaml.safe_load((REPO / "configs" / "semantickitti_classes.yaml").read_text(encoding="utf-8"))
    names = ["unlabeled"] + classes["class_names"]
    learning_map = classes["learning_map"]
    known = np.zeros(2**16, dtype=bool)
    known[list(learning_map)] = True

    expected = splits.frames_per_sequence()
    start = time.time()
    points, frames_with, raw_points, n_frames = count_labels(args.labels, learning_map, expected, progress=True)

    problems = []
    for seq, n in expected.items():
        if n_frames[seq] != n:
            problems.append(f"seq {seq:02d}: {n_frames[seq]} label files, protocol says {n}")
    raw_total = sum(raw_points.values())
    unknown = {int(r): int(raw_total[r]) for r in np.flatnonzero(raw_total) if not known[r]}
    if unknown:
        problems.append(f"raw labels missing from learning_map: {unknown}")

    roles = {role: list(splits.sequences(role)) for role in splits.ROLES}
    role_points = {r: sum(points[s] for s in seqs) for r, seqs in roles.items()}
    role_frames_with = {r: sum(frames_with[s] for s in seqs) for r, seqs in roles.items()}
    role_frames = {r: sum(n_frames[s] for s in seqs) for r, seqs in roles.items()}
    absent = {r: [names[c] for c in range(1, NUM_MAPPED) if role_points[r][c] == 0] for r in roles}

    # ------------------------------------------------------------------ report
    lines = ["# Class counts (day-1 check b)", "",
             "Points per class, counted over every frame of a role. `%` is the share of the role's",
             "labelled points; `frames` is how many frames contain at least one point of the class.", ""]
    head = "| class |" + "".join(f" {r} points | % | frames |" for r in roles)
    lines += [head, "| --- |" + " ---: | ---: | ---: |" * len(roles)]
    for c in range(1, NUM_MAPPED):
        row = f"| {names[c]} |"
        for r in roles:
            labelled = role_points[r][1:].sum()
            row += f" {role_points[r][c]:,} | {100 * role_points[r][c] / labelled:.4f} | {role_frames_with[r][c]:,} |"
        lines.append(row)
    row_all = "| **labelled points** |"
    row_unl = "| unlabeled (ignored) |"
    for r in roles:
        total = role_points[r].sum()
        row_all += f" {role_points[r][1:].sum():,} | 100 | {role_frames[r]:,} |"
        row_unl += f" {role_points[r][0]:,} | ({100 * role_points[r][0] / total:.2f} of all) | |"
    lines += [row_all, row_unl, "", "## Classes with no point in a role", ""]
    for r in roles:
        lines.append(f"- `{r}` (sequences {', '.join(f'{s:02d}' for s in roles[r])}): "
                     + (", ".join(absent[r]) if absent[r] else "none"))
    lines += ["", "## Points per class and sequence", "",
              "| class |" + "".join(f" {s:02d} |" for s in expected), "| --- |" + " ---: |" * len(expected)]
    for c in range(NUM_MAPPED):
        lines.append(f"| {names[c]} |" + "".join(f" {points[s][c]:,} |" for s in expected))
    lines.append("| frames |" + "".join(f" {n_frames[s]:,} |" for s in expected))
    report = "\n".join(lines) + "\n"

    out_dir = results_dir("day1")
    (out_dir / "class_counts.md").write_text(report, encoding="utf-8", newline="\n")
    write_json(out_dir / "class_counts.json", {
        "class_names": names,
        "per_sequence": {f"{s:02d}": {
            "frames": n_frames[s],
            "points": points[s].tolist(),
            "frames_with_class": frames_with[s].tolist(),
            "raw_points": {int(r): int(raw_points[s][r]) for r in np.flatnonzero(raw_points[s])},
        } for s in expected},
        "per_role": {r: {
            "sequences": roles[r],
            "frames": role_frames[r],
            "points": role_points[r].tolist(),
            "frames_with_class": role_frames_with[r].tolist(),
            "absent_classes": absent[r],
        } for r in roles},
        "problems": problems,
    })

    print(report)
    print(f"{sum(n_frames.values())} frames, {int(raw_total.sum()):,} points, {time.time() - start:.0f} s")
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
