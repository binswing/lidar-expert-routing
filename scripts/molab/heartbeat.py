"""Day-1 check (d): does a background process survive on molab with no running cell?

`start` launches a detached process that appends one line per minute to a log (and,
with --gpu, does a small GPU computation each time, like a training job would).
Close the tab, come back after more than 2 hours, and run `status`.

    python scripts/molab/heartbeat.py start --hours 4 --gpu --log /path/in/persistent/storage/heartbeat.log
    python scripts/molab/heartbeat.py status --log /path/in/persistent/storage/heartbeat.log
    python scripts/molab/heartbeat.py stop --log /path/in/persistent/storage/heartbeat.log

Put the log in the folder that persists between sessions: if molab kills the whole
session, the log still shows when the last beat happened.

`start` is safe to repeat. marimo re-runs cells on its own (for example when a
notebook restarts), so if the log already holds a run, `start` only prints the
status and starts nothing. Use `start --restart` to begin a new run on purpose; it
is appended to the same log and `status` then reports every run.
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
        append(log, f"signal {signal.Signals(signum).name} {now()} pid={os.getpid()}")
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
        append(log, f"beat {beat} {now()} pid={os.getpid()} elapsed_s={time.time() - start:.0f}{extra}")
        beat += 1
        time.sleep(max(0.0, start + beat * interval - time.time()))
    append(log, f"done {now()} pid={os.getpid()} beats={beat}")


def read_log(log: Path) -> list[dict]:
    """Every run in the log, oldest first: its start line, its beats and its other lines.

    Every line carries the pid of the process that wrote it, so lines are matched to
    their own run even if two runs ever wrote at the same time. Lines without a pid
    (written by the first version of this script) belong to the newest run.
    """
    runs: list[dict] = []
    for line in log.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        fields = dict(p.split("=", 1) for p in parts if "=" in p)
        pid = int(fields["pid"]) if "pid" in fields else None
        if parts[0] == "start":
            runs.append({"time": datetime.datetime.fromisoformat(parts[1]), "pid": pid if pid is not None else -1,
                         "hours": fields.get("hours"), "interval": float(fields.get("interval", 60)),
                         "gpu": fields.get("gpu"), "beats": [], "events": []})
            continue
        owner = next((r for r in reversed(runs) if pid in (None, r["pid"])), None)
        if owner is None:
            continue  # a line from a process whose start line is not in this log
        if parts[0] == "beat":
            owner["beats"].append((int(parts[1]), datetime.datetime.fromisoformat(parts[2])))
        else:
            owner["events"].append(line)
    return runs


def alive(pid: int) -> bool:
    """Is the heartbeat with this pid still running? (A new session may reuse the number for another process.)"""
    if pid <= 0:
        return False
    if Path("/proc/self").exists():  # Linux (molab)
        try:
            return b"heartbeat.py" in Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            return False
    if os.name == "nt":  # laptop smoke tests only; os.kill(pid, 0) would end the process on Windows
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in out.split()
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_last_run(log: Path) -> None:
    """End the newest run if it is still going, so two runs never write to the log at the same time."""
    runs = read_log(log) if log.exists() else []
    pid = runs[-1]["pid"] if runs else -1
    if not alive(pid):
        print(f"no heartbeat is running (last pid: {pid})")
        return
    os.kill(pid, signal.SIGTERM)
    deadline = time.time() + 15
    while alive(pid) and time.time() < deadline:
        time.sleep(0.2)
    print(f"stopped pid {pid}" if not alive(pid) else f"pid {pid} did not stop within 15 s")


def print_status(log: Path) -> None:
    runs = read_log(log)
    print("=== heartbeat status ===")
    print(f"now:        {now()}")
    print(f"log:        {log}  ({len(runs)} run{'s' if len(runs) != 1 else ''})")
    if not runs:
        print("no run has written to the log yet (a run that was just started needs a few seconds).")
    for number, r in enumerate(runs, 1):
        last = number == len(runs)
        print(f"--- run {number} ---")
        print(f"started:    {r['time']}  (pid {r['pid']}, gpu={r['gpu']}, planned {r['hours']} h)")
        lived = 0.0
        if r["beats"]:
            times = [t for _, t in r["beats"]]
            gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
            lived = (times[-1] - r["time"]).total_seconds()
            print(f"last beat:  {times[-1]}  (beat {r['beats'][-1][0]}, {lived / 3600:.2f} h after the start)")
            print(f"beats:      {len(times)}; largest gap {max(gaps, default=0):.0f} s (expected {r['interval']:.0f} s)")
            late = [(str(times[i]), round(g)) for i, g in enumerate(gaps) if g > 3 * r["interval"]]
            if late:
                print(f"pauses longer than 3 intervals (start, seconds): {late[:10]}")
        for line in r["events"]:
            print(f"event:      {line}")
        running = last and alive(r["pid"])
        if last:
            print(f"process:    {'still running' if running else 'not running'}")
        print(f"check (d):  survived {lived / 3600:.2f} h in the background;",
              "target of 2 h met" if lived >= 7200 else "2 h not reached" + (" yet" if running else ""))
    errors = Path(str(log) + ".out")
    if errors.exists() and errors.stat().st_size:
        print("--- output of the background process (errors, if any) ---")
        print(errors.read_text(encoding="utf-8", errors="replace")[-2000:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["start", "status", "stop", "_run"])
    parser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--hours", type=float, default=4.0)
    parser.add_argument("--interval", type=float, default=60.0, help="seconds between beats")
    parser.add_argument("--gpu", action="store_true", help="also do a small GPU computation at every beat")
    parser.add_argument("--restart", action="store_true", help="start: begin a new run although the log has one")
    parser.add_argument("--wait", type=float, default=120.0, help="start: seconds to wait for the first beat")
    args = parser.parse_args()
    log = args.log.resolve()

    if args.command == "_run":
        run(log, args.hours, args.interval, args.gpu)
        return 0

    if args.command == "start":
        if log.exists() and read_log(log) and not args.restart:
            print("The log already holds a run, so nothing was started (use --restart for a new run).")
            print_status(log)
            return 0
        if args.restart:
            stop_last_run(log)
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "_run", "--log", str(log),
               "--hours", str(args.hours), "--interval", str(args.interval)] + (["--gpu"] if args.gpu else [])
        with open(str(log) + ".out", "ab") as out:
            # start_new_session detaches the process from this cell, so it outlives it
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True)
        print(f"started pid {proc.pid}; log: {log}")
        known = len(read_log(log)) if log.exists() else 0
        deadline = time.time() + args.wait
        while time.time() < deadline and proc.poll() is None:  # wait until the new run has written its first beat
            runs = read_log(log) if log.exists() else []
            if len(runs) > known and runs[-1]["beats"]:
                print(f"first beat written at {runs[-1]['beats'][0][1]}")
                print("Now make sure no cell is running, close the tab, and run `status` after more than 2 hours.")
                return 0
            time.sleep(0.5)
        died = proc.poll() is not None
        print(f"FAILED: the background process {'stopped' if died else 'wrote no beat'} within {args.wait:.0f} s.")
        if log.exists():
            print_status(log)
        else:
            print(Path(str(log) + ".out").read_text(encoding="utf-8", errors="replace")[-2000:])
        return 1

    if not log.exists():
        print(f"no log at {log}. If it was in a non-persistent folder, the session was reset.")
        return 1

    if args.command == "stop":
        stop_last_run(log)
        return 0

    print_status(log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
