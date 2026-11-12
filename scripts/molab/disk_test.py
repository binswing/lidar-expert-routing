"""Day-1 check (c): can the molab disk hold 70 GB?

Writes 1 GiB files of random data until the target is reached, reads everything
back and verifies it, then deletes the files. It also records memory use before
and after, to show that the data went to a real disk and not into RAM.

    python scripts/molab/disk_test.py --dir /tmp/disk_test --gb 70

Writes results/day1/disk_test.json. Stops cleanly if the disk fills up.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts._common import results_dir, write_json  # noqa: E402
from scripts.molab.probe_env import meminfo, mount_of  # noqa: E402

CHUNK = 64 * 2**20          # 64 MiB
CHUNKS_PER_FILE = 16        # 1 GiB per file
STAMP = 16                  # bytes at the start of each chunk that make it unique


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="/tmp/disk_test", help="folder to write into (created, then deleted)")
    parser.add_argument("--gb", type=int, default=70, help="how many GiB to write")
    args = parser.parse_args()

    target = Path(args.dir)
    target.mkdir(parents=True, exist_ok=True)
    block = bytearray(os.urandom(CHUNK))
    tail_crc = zlib.crc32(memoryview(block)[STAMP:])

    report = {"dir": str(target), "filesystem": mount_of(str(target)), "target_GiB": args.gb,
              "memory_before": meminfo(), "free_GB_before": round(shutil.disk_usage(target).free / 1e9, 1)}
    print(f"writing {args.gb} GiB to {target} ({report['filesystem']}); free before: {report['free_GB_before']} GB")

    written = 0
    error = None
    try:
        start = time.time()
        for i in range(args.gb):
            with open(target / f"{i:03d}.dat", "wb", buffering=0) as f:
                for j in range(CHUNKS_PER_FILE):
                    block[:STAMP] = i.to_bytes(8, "little") + j.to_bytes(8, "little")
                    f.write(block)
                os.fsync(f.fileno())
            written += 1
            if written % 10 == 0:
                print(f"  wrote {written} GiB, {written * 1024 / (time.time() - start):.0f} MiB/s so far", flush=True)
        report["write_MiB_per_s"] = round(written * 1024 / (time.time() - start))
    except OSError as err:
        error = f"write stopped after {written} GiB: {err}"
    report["written_GiB"] = written
    report["memory_after_write"] = meminfo()
    report["free_GB_after_write"] = round(shutil.disk_usage(target).free / 1e9, 1)

    bad = 0
    try:
        start = time.time()
        for i in range(written):
            with open(target / f"{i:03d}.dat", "rb", buffering=0) as f:
                for j in range(CHUNKS_PER_FILE):
                    chunk = f.read(CHUNK)
                    stamp = i.to_bytes(8, "little") + j.to_bytes(8, "little")
                    if len(chunk) != CHUNK or chunk[:STAMP] != stamp or zlib.crc32(memoryview(chunk)[STAMP:]) != tail_crc:
                        bad += 1
            if (i + 1) % 10 == 0:
                print(f"  verified {i + 1} GiB", flush=True)
        if written:
            report["read_and_verify_MiB_per_s"] = round(written * 1024 / (time.time() - start))
    except OSError as err:
        error = (error + "; " if error else "") + f"read failed: {err}"
    finally:
        shutil.rmtree(target, ignore_errors=True)
    report["corrupt_chunks"] = bad
    report["error"] = error
    report["free_GB_after_cleanup"] = round(shutil.disk_usage(target.parent).free / 1e9, 1)
    report["passed"] = error is None and bad == 0 and written == args.gb

    write_json(results_dir("day1") / "disk_test.json", report)
    print("=== disk test ===")
    for key, value in report.items():
        print(f"{key}: {value}")
    print("check (c):", "OK" if report["passed"] else "FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
