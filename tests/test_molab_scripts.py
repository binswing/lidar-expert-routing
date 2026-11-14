"""The parts of the molab scripts that can be checked without molab."""
from __future__ import annotations

from scripts.molab import heartbeat, install


def test_heartbeat_reads_the_log_written_by_its_first_version(tmp_path):
    # the format of the run recorded on molab on 13 Nov 2026: beat lines without a pid
    log = tmp_path / "heartbeat.log"
    log.write_text("start 2026-11-13T00:59:54+00:00 pid=767 hours=4.0 interval=60.0 gpu=True\n"
                   "beat 0 2026-11-13T00:59:54+00:00 elapsed_s=0 gpu_ms=3.1 gpu_ok=True\n"
                   "beat 1 2026-11-13T01:00:54+00:00 elapsed_s=60 gpu_ms=0.4 gpu_ok=True\n"
                   "beat 2 2026-11-13T01:01:54+00:00 elapsed_s=120 gpu_ms=0.4 gpu_ok=True\n"
                   "done 2026-11-13T04:59:54+00:00 beats=240\n", encoding="utf-8")
    (run,) = heartbeat.read_log(log)
    assert run["pid"] == 767 and run["gpu"] == "True" and run["interval"] == 60.0
    assert [number for number, _ in run["beats"]] == [0, 1, 2]
    assert run["events"] == ["done 2026-11-13T04:59:54+00:00 beats=240"]


def test_heartbeat_keeps_two_runs_apart_even_if_their_lines_interleave(tmp_path):
    log = tmp_path / "heartbeat.log"
    log.write_text("beat 9 2026-11-13T00:00:00+00:00 pid=5 elapsed_s=540\n"  # its start line is not in this log
                   "start 2026-11-13T01:00:00+00:00 pid=10 hours=4.0 interval=60.0 gpu=False\n"
                   "beat 0 2026-11-13T01:00:00+00:00 pid=10 elapsed_s=0\n"
                   "start 2026-11-13T01:00:30+00:00 pid=20 hours=4.0 interval=60.0 gpu=False\n"
                   "beat 0 2026-11-13T01:00:30+00:00 pid=20 elapsed_s=0\n"
                   "beat 1 2026-11-13T01:01:00+00:00 pid=10 elapsed_s=60\n"
                   "signal SIGTERM 2026-11-13T01:01:10+00:00 pid=10\n"
                   "beat 1 2026-11-13T01:01:30+00:00 pid=20 elapsed_s=60\n", encoding="utf-8")
    first, second = heartbeat.read_log(log)
    assert (first["pid"], [n for n, _ in first["beats"]], len(first["events"])) == (10, [0, 1], 1)
    assert (second["pid"], [n for n, _ in second["beats"]], second["events"]) == (20, [0, 1], [])


def state(version="2.11.0+cu130", cuda="13.0", path="/base/torch", packages=None):
    return {"packages": packages or {"torch": "2.11.0", "torchvision": "0.26.0"},
            "torch": {"version": version, "cuda": cuda, "path": path}}


def test_install_verdict():
    code, message = install.verdict(state(), state(), 0)
    assert code == 0 and "untouched" in message

    # what happened on molab: same version and CUDA build, but imported from the notebook's environment
    code, message = install.verdict(state(), state(path="/tmp/uv-venv/lib/torch"), 0)
    assert code == 0 and "own copy" in message and "/tmp/uv-venv/lib/torch" in message and "/base/torch" in message

    for changed in (state(version="2.11.0+cu126", cuda="12.6"), state(version="2.12.0+cu130"),
                    state(packages={"torch": "2.11.0", "torchvision": "0.27.0"}),
                    {"packages": {}, "torch": None}):
        code, message = install.verdict(state(), changed, 0)
        assert code == 1 and "Stop here" in message

    code, message = install.verdict(state(), state(), 1)
    assert code == 1 and "torch is unchanged" in message
    code, message = install.verdict(state(), state(version="2.12.0"), 1)
    assert code == 1 and "torch changed" in message


# ---------------------------------------------------------------- job.py: background jobs

def job(*args):
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "molab" / "job.py"
    return subprocess.run([sys.executable, str(script), *map(str, args)], capture_output=True, text=True)


def test_job_runs_in_the_background_and_is_never_started_twice(tmp_path):
    import sys
    import time

    marker = tmp_path / "stop"
    program = ("import pathlib, sys, time\n"
               "print('working', flush=True)\n"
               f"while not pathlib.Path({str(marker)!r}).exists(): time.sleep(0.2)\n"
               "print('finishing', flush=True)\n"
               "sys.exit(7)\n")
    common = ("--name", "demo", "--dir", tmp_path / "jobs")

    assert "never started" in job("status", *common).stdout
    first = job("start", *common, "--wait", 3, "--", sys.executable, "-c", program)
    assert first.returncode == 0 and "RUNNING" in first.stdout and "working" in first.stdout, first.stdout + first.stderr

    second = job("start", *common, "--wait", 3, "--", sys.executable, "-c", program)   # what a re-run cell does
    assert "already running, so nothing was started" in second.stdout
    log = tmp_path / "jobs" / "demo.log"
    assert log.read_text().count("=== job demo: started") == 1

    marker.write_text("")                                     # let the command finish by itself
    for _ in range(100):
        if "ended" in log.read_text():
            break
        time.sleep(0.2)
    text = log.read_text()
    assert "finishing" in text and "exit code 7" in text
    assert "not running" in job("status", *common).stdout
    assert "nothing to stop" in job("stop", *common).stdout


def test_job_stop_ends_a_running_job(tmp_path):
    import sys

    common = ("--name", "sleeper", "--dir", tmp_path / "jobs")
    started = job("start", *common, "--wait", 2, "--", sys.executable, "-c", "import time; print('up', flush=True); time.sleep(600)")
    assert "RUNNING" in started.stdout, started.stdout + started.stderr
    stopped = job("stop", *common)
    assert "not running" in stopped.stdout, stopped.stdout + stopped.stderr
    assert "nothing to stop" in job("stop", *common).stdout


def test_job_start_reports_a_command_that_fails_at_once(tmp_path):
    import sys

    failed = job("start", "--name", "broken", "--dir", tmp_path / "jobs", "--wait", 20, "--",
                 sys.executable, "-c", "raise SystemExit('no data on disk')")
    assert failed.returncode == 1 and "ended within" in failed.stdout
    assert "no data on disk" in failed.stdout and "exit code 1" in failed.stdout
