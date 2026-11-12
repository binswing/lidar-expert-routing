"""Day-1 check (d): does a background process survive on molab with no running cell?

`start` launches a detached process that appends one line per minute to a log (and,
with --gpu, does a small GPU computation each time, like a training job would).
Close the tab, come back after more than 2 hours, and run `status`.

    python scripts/molab/heartbeat.py start --hours 4 --gpu --log /path/in/persistent/storage/heartbeat.log
    python scripts/molab/heartbeat.py status --log /path/in/persistent/storage/heartbeat.log
    python scripts/molab/heartbeat.py stop --log /path/in/persistent/storage/heartbeat.log

Put the log in the folder that persists between sessions: if molab kills the whole
session, the log still shows when the last beat happened.
"""
from __future__ import annotations

import argparse
import datetime
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_LOG = Path(__file__).resolve().parents[2] / "results" / "day1" / "heartbeat.log"


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def append(log: Path, line: str) -> None:
    with open(log, "a", encoding="utf-8") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


def run(log: Path, hours: float, interval: float, gpu: bool) -> None:
    """The background process itself."""
    def on_signal(signum, _frame):
        append(log, f"signal {signal.Signals(signum).name} {now()}")
        sys.exit(1)

    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        if hasattr(signal, name):  # SIGHUP does not exist on Windows
            signal.signal(getattr(signal, name), on_signal)

    device = None
    if gpu:
        import torch

        device = torch.device("cuda")
        weights = torch.randn(2048, 2048, device=device)

    append(log, f"start {now()} pid={os.getpid()} hours={hours} interval={interval} gpu={gpu}")
    start = time.time()
    beat = 0
    while time.time() - start < hours * 3600:
        extra = ""
        if device is not None:
            t0 = time.time()
            value = float((weights @ weights).float().abs().mean())
            extra = f" gpu_ms={1000 * (time.time() - t0):.1f} gpu_ok={value == value}"
        append(log, f"beat {beat} {now()} elapsed_s={time.time() - start:.0f}{extra}")
        beat += 1
        time.sleep(max(0.0, start + beat * interval - time.time()))
    append(log, f"done {now()} beats={beat}")


def read_log(log: Path) -> tuple[dict, list[tuple[int, datetime.datetime]], list[str]]:
    header: dict = {}
    beats, others = [], []
    for line in log.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts[0] == "start":
            header = dict(p.split("=") for p in parts[2:])
            header["time"] = datetime.datetime.fromisoformat(parts[1])
            beats, others = [], []  # a new run begins
        elif parts[0] == "beat":
            beats.append((int(parts[1]), datetime.datetime.fromisoformat(parts[2])))
        else:
            others.append(line)
    return header, beats, others


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["start", "status", "stop", "_run"])
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--interval", type=float, default=60.0, help="seconds between beats")
    parser.add_argument("--gpu", action="store_true", help="also do a small GPU computation at every beat")
    args = parser.parse_args()
    log = args.log.resolve()

    if args.command == "_run":
        run(log, args.hours, args.interval, args.gpu)
        return 0

    if args.command == "start":
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "_run", "--log", str(log),
               "--hours", str(args.hours), "--interval", str(args.interval)] + (["--gpu"] if args.gpu else [])
        with open(str(log) + ".out", "ab") as out:
            # start_new_session detaches the process from this cell, so it outlives it
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
        print(f"started pid {proc.pid}; log: {log}")
        print("Now make sure no cell is running, close the tab, and run `status` after more than 2 hours.")
        return 0

    if not log.exists():
        print(f"no log at {log}. If it was in a non-persistent folder, the session was reset.")
        return 1
    header, beats, others = read_log(log)
    pid = int(header.get("pid", -1))

    if args.command == "stop":
        if alive(pid):
            os.kill(pid, signal.SIGTERM)
            print(f"stopped pid {pid}")
        else:
            print(f"pid {pid} is not running")
        return 0

    interval = float(header.get("interval", 60))
    print("=== heartbeat status ===")
    print(f"now:        {now()}")
    print(f"started:    {header.get('time')}  (pid {pid}, gpu={header.get('gpu')}, planned {header.get('hours')} h)")
    if beats:
        times = [t for _, t in beats]
        gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
        lived = (times[-1] - header["time"]).total_seconds()
        print(f"last beat:  {times[-1]}  (beat {beats[-1][0]}, {lived / 3600:.2f} h after the start)")
        print(f"beats:      {len(beats)}; largest gap {max(gaps, default=0):.0f} s (expected {interval:.0f} s)")
        late = [(str(times[i]), round(g)) for i, g in enumerate(gaps) if g > 3 * interval]
        if late:
            print(f"pauses longer than 3 intervals (start, seconds): {late[:10]}")
    for line in others:
        print(f"event:      {line}")
    print(f"process:    {'still running' if alive(pid) else 'not running'}")
    if beats:
        print(f"check (d):  survived {lived / 3600:.2f} h in the background;", "target of 2 h met" if lived >= 7200 else
              "not yet 2 h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
