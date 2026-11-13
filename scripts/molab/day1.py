"""Run the molab day-1 checks (docs/PLAN.md §11) in order and print one report.

    python scripts/molab/day1.py --persist /path/to/persistent/folder
    python scripts/molab/day1.py --persist ... --only check          # run one step again
    python scripts/molab/day1.py --persist ... --skip disk,heartbeat

Steps:
    probe      hardware, disks and installed packages (read-only; runs before the install on purpose)
    install    requirements.txt, with the preinstalled torch pinned
    check      check (e): GPU, spconv, patched Pointcept imports, a few SpUNet steps on synthetic scans
    disk       check (c): write, verify and delete 70 GiB
    heartbeat  check (d): start the background process (it reports later, see heartbeat.py status)

A failed step does not stop the later ones. Everything printed is also saved to
results/day1/day1_report.txt. Each step is an ordinary script that also runs alone.
"""
from __future__ import annotations

import argparse
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts._common import mask_secrets, results_dir  # noqa: E402
from scripts.molab.probe_env import mount_of  # noqa: E402

HERE = Path(__file__).resolve().parent
STEPS = ("probe", "install", "check", "disk", "heartbeat")


def commands(args: argparse.Namespace) -> dict[str, list[str]]:
    python = sys.executable  # the interpreter this script runs under, so every step sees the same packages
    return {
        "probe": [python, str(HERE / "probe_env.py")],
        "install": [python, str(HERE / "install.py")],
        "check": [python, str(HERE / "check_install.py")],
        "disk": [python, str(HERE / "disk_test.py"), "--dir", str(args.disk_dir), "--gb", str(args.disk_gb)],
        "heartbeat": [python, str(HERE / "heartbeat.py"), "start", "--hours", "4", "--gpu",
                      "--log", str(args.persist / "heartbeat.log")],
    }


def names(text: str | None) -> list[str]:
    chosen = [name.strip() for name in (text or "").split(",") if name.strip()]
    unknown = [name for name in chosen if name not in STEPS]
    if unknown:
        raise SystemExit(f"unknown step(s) {unknown}; the steps are {list(STEPS)}")
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--persist", type=Path, required=True,
                        help="the folder that survives between molab sessions; the heartbeat log goes here")
    parser.add_argument("--only", help="comma-separated steps to run (default: all)")
    parser.add_argument("--skip", help="comma-separated steps to leave out")
    parser.add_argument("--disk-dir", type=Path, default=Path("/tmp/disk_test"))
    parser.add_argument("--disk-gb", type=int, default=70)
    args = parser.parse_args()
    args.persist = args.persist.resolve()
    skip = names(args.skip)
    todo = [name for name in (names(args.only) or STEPS) if name not in skip]

    report = open(results_dir("day1") / "day1_report.txt", "w", encoding="utf-8", newline="\n")

    def emit(text: str = "") -> None:
        text = mask_secrets(text)
        print(text, flush=True)
        report.write(text + "\n")
        report.flush()

    emit(f"##### day-1 checks, {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')} #####")
    emit(f"python: {sys.executable}")
    emit(f"steps: {todo}")
    emit(f"persistent folder: {args.persist} (exists: {args.persist.is_dir()}; {mount_of(str(args.persist))})")

    environment = dict(os.environ, PYTHONUNBUFFERED="1")  # so each step's lines appear as they are printed
    summary = []
    for name in todo:
        cmd = commands(args)[name]
        emit()
        emit(f"##### step: {name} #####")
        emit("$ " + " ".join(cmd))
        start = time.time()
        proc = subprocess.Popen(cmd, cwd=REPO, env=environment, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in proc.stdout:
            emit(line.rstrip("\n"))
        code = proc.wait()
        summary.append((name, code, time.time() - start))
        emit(f"[{name}: exit code {code}, {summary[-1][2]:.0f} s]")

    emit()
    emit("##### summary #####")
    for name, code, seconds in summary:
        emit(f"{name:<10} {'ok' if code == 0 else 'FAILED (exit code %d)' % code:<24} {seconds:6.0f} s")
    emit("Copy everything from the first ##### line down to here and send it back.")
    report.close()
    return 0 if all(code == 0 for _, code, _ in summary) else 1


if __name__ == "__main__":
    sys.exit(main())
