"""Record the molab hardware and software. Read-only: installs and changes nothing.

    python scripts/molab/probe_env.py

Writes results/day1/env.json and prints a short report to paste back.
"""
from __future__ import annotations

import datetime
import importlib.metadata as metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts._common import results_dir, write_json  # noqa: E402

PACKAGES = [
    "torch", "torchvision", "torchaudio", "numpy", "scipy", "pillow", "pyyaml", "pytest",
    "spconv-cu126", "torch_geometric", "timm", "addict", "yapf", "termcolor", "tensorboardX",
    "wandb", "packaging", "huggingface_hub", "fsspec", "aiohttp", "marimo",
    "torch_scatter", "torch_cluster", "peft", "open3d",
]
PATHS = ["/tmp", "/marimo", str(Path.home()), os.getcwd()]


def run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return (out.stdout or out.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as err:
        return f"unavailable ({type(err).__name__})"


def meminfo() -> dict:
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":")
            if key in ("MemTotal", "MemAvailable", "Shmem", "Cached"):
                info[key + "_GiB"] = round(int(value.split()[0]) / 2**20, 1)
    except OSError:
        pass
    return info


def mount_of(path: str) -> str:
    """Filesystem type and device of the mount that holds `path`."""
    best = ("", "unknown")
    try:
        real = os.path.realpath(path)
        for line in Path("/proc/mounts").read_text().splitlines():
            device, mount, fstype = line.split()[:3]
            if (real == mount or real.startswith(mount.rstrip("/") + "/")) and len(mount) > len(best[0]):
                best = (mount, f"{fstype} on {device}")
    except OSError:
        pass
    return best[1]


def main() -> None:
    env = {
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "cpus": os.cpu_count(),
        "cpus_usable": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "memory": meminfo(),
        "cwd": os.getcwd(),
    }
    try:
        env["cgroup_memory_max"] = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    except OSError:
        pass

    env["disks"] = {}
    for path in dict.fromkeys(PATHS):
        if os.path.isdir(path):
            usage = shutil.disk_usage(path)
            env["disks"][path] = {"total_GB": round(usage.total / 1e9, 1), "free_GB": round(usage.free / 1e9, 1),
                                  "filesystem": mount_of(path)}

    env["gpu"] = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                      "--format=csv,noheader"])
    env["tools"] = {}
    for name in ("nvcc", "gcc", "uv", "git"):
        lines = run([name, "--version"]).splitlines() if shutil.which(name) else ["missing"]
        # nvcc prints its version on the line that contains "release"; the others on the first line
        env["tools"][name] = next((line for line in lines if "release" in line), lines[0] if lines else "")

    try:
        import torch

        env["torch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda,
                        "cuda_available": torch.cuda.is_available()}
        if torch.cuda.is_available():
            env["torch"]["device"] = torch.cuda.get_device_name(0)
            env["torch"]["capability"] = "sm_%d%d" % torch.cuda.get_device_capability(0)
            env["torch"]["cudnn"] = torch.backends.cudnn.version()
    except Exception as err:  # the probe must never crash
        env["torch"] = {"error": repr(err)}

    env["packages"] = {}
    for name in PACKAGES:
        try:
            env["packages"][name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            env["packages"][name] = "missing"

    # only whether the secrets exist, never their values
    env["secrets_set"] = {name: bool(os.environ.get(name)) for name in ("HF_TOKEN", "KITTI_VELODYNE_URL")}

    write_json(results_dir("day1") / "env.json", env)

    print("=== molab environment ===")
    for key in ("time_utc", "python", "platform", "cpus", "cpus_usable", "memory", "cwd", "gpu", "torch", "tools"):
        print(f"{key}: {env.get(key)}")
    for path, disk in env["disks"].items():
        print(f"disk {path}: {disk}")
    present = {k: v for k, v in env["packages"].items() if v != "missing"}
    print(f"installed: {present}")
    print(f"missing: {[k for k, v in env['packages'].items() if v == 'missing']}")
    print(f"secrets set: {env['secrets_set']}")


if __name__ == "__main__":
    main()
