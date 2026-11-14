"""The pinned upstream code of the experts: clone, check out the pinned commit, apply our patch.

    python -m experts.upstream            # prepare every upstream repo
    python -m experts.upstream pointcept  # prepare one

Upstream code is never copied into this repo. An expert is a pinned commit plus one
patch file in this folder (experts/README.md). `prepare` is safe to repeat: when the
checkout already holds exactly this patch it changes nothing.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

UPSTREAM = {
    "pointcept": {
        "url": "https://github.com/Pointcept/Pointcept.git",
        "commit": "77f87abe69bf098ebccf3e9b08400963954af6ac",  # upstream main, 2 Nov 2026
        "folder": "Pointcept",
        "patch": HERE / "pointcept.patch",
    },
    "cenet": {
        "url": "https://github.com/huixiancheng/CENet.git",
        "commit": "9a84103d186a1f93637cae3d96426760deb04140",  # upstream main, 28 Mar 2023
        "folder": "CENet",
        "patch": HERE / "cenet.patch",
    },
}
MARKER = ".lidar_routing_patch"  # holds the sha256 of the patch that is applied in a checkout


def root() -> Path:
    """Where the upstream repos live: $UPSTREAM_ROOT, or /tmp/upstream (molab)."""
    return Path(os.environ.get("UPSTREAM_ROOT", "/tmp/upstream"))


def folder(name: str) -> Path:
    return root() / UPSTREAM[name]["folder"]


def _git(*args: str, cwd: Path, check: bool = True) -> subprocess.CompletedProcess:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}:\n{out.stdout}{out.stderr}")
    return out


def patch_sha(name: str) -> str:
    # line endings are normalised so that a Windows checkout of this repo gives the same value
    return hashlib.sha256(UPSTREAM[name]["patch"].read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def is_prepared(name: str) -> bool:
    """True if the checkout is at the pinned commit and holds exactly the current patch."""
    spec, where = UPSTREAM[name], folder(name)
    marker = where / MARKER
    if not (where / ".git").exists() or not marker.exists() or marker.read_text().strip() != patch_sha(name):
        return False
    if _git("rev-parse", "HEAD", cwd=where).stdout.strip() != spec["commit"]:
        return False
    return _git("apply", "--reverse", "--check", str(spec["patch"]), cwd=where, check=False).returncode == 0


def prepare(name: str) -> tuple[Path, str]:
    """Make the checkout ready and return (folder, what was done)."""
    spec, where = UPSTREAM[name], folder(name)
    if is_prepared(name):
        return where, f"{name}: commit {spec['commit'][:7]} with {spec['patch'].name} was already in place"
    if not (where / ".git").exists():
        where.parent.mkdir(parents=True, exist_ok=True)
        # no line-ending conversion: the patch must apply to the files exactly as upstream stores them
        subprocess.run(["git", "-c", "core.autocrlf=false", "clone", "--quiet", spec["url"], str(where)], check=True)
        _git("config", "core.autocrlf", "false", cwd=where)
    # back to the untouched pinned commit, then the patch; the checkout holds no work of its own
    _git("checkout", "--quiet", "--force", spec["commit"], cwd=where)
    _git("clean", "-fdq", cwd=where)
    _git("apply", "--check", str(spec["patch"]), cwd=where)
    _git("apply", str(spec["patch"]), cwd=where)
    (where / MARKER).write_text(patch_sha(name))
    changed = [line for line in _git("status", "--short", cwd=where).stdout.splitlines() if MARKER not in line]
    return where, f"{name}: commit {spec['commit'][:7]}, {spec['patch'].name} applied now, {len(changed)} files changed"


def use(name: str) -> Path:
    """Prepare the checkout and put it on the import path. Returns its folder."""
    where, _ = prepare(name)
    if str(where) not in sys.path:
        sys.path.insert(0, str(where))
    # data loader workers that are started as new processes (Windows) find it through the environment
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    for extra in (str(where), str(HERE.parent)):
        if extra not in paths:
            paths.append(extra)
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    return where


def main() -> int:
    names = sys.argv[1:] or list(UPSTREAM)
    for name in names:
        if name not in UPSTREAM:
            print(f"unknown upstream '{name}'; known: {list(UPSTREAM)}")
            return 2
        print(prepare(name)[1], f"({folder(name)})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
