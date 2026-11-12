"""Write or check the frame lists in data/splits/ (docs/PLAN.md §4).

    python scripts/make_splits.py                  # write semantickitti_<role>.txt from the YAML
    python scripts/make_splits.py --check          # exit 1 if a list differs from the YAML
    python scripts/make_splits.py --check --root D # also check scans and labels on disk

D is the KITTI-layout folder that contains `sequences/`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import splits  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="do not write; fail if the lists drifted from the YAML")
    parser.add_argument("--root", help="KITTI-layout folder (contains sequences/); also check scans and labels on disk")
    args = parser.parse_args()

    ok = True
    total = 0
    for role in splits.ROLES:
        path = splits.list_path(role)
        wanted = splits.frames_from_yaml(role)
        total += len(wanted)
        if args.check:
            listed = tuple(path.read_text(encoding="utf-8").split()) if path.exists() else None
            same = listed == wanted
            ok &= same
            print(f"{'ok   ' if same else 'DRIFT'} {path.name}: {len(wanted)} frames expected")
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(wanted) + "\n")
            print(f"wrote {path.name}: {len(wanted)} frames")
    print(f"total: {total} frames")

    if args.root:
        for role in splits.ROLES:
            try:
                n = splits.check_on_disk(args.root, role)
                print(f"ok    on disk {role}: {n} frames with scan and label")
            except splits.ProtocolError as err:
                ok = False
                print(f"FAIL  {err}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
