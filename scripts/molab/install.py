"""Install requirements.txt on molab at the versions that passed the day-1 checks.

What happens on molab (seen on 13 Nov 2026): a notebook runs in the Python
environment /tmp/uv-venv. The preinstalled torch 2.11.0+cu130 can be imported from
it but is not installed *in* it, and the installer (`uv pip install`) only looks at
what is in it. So the installer adds its own copy of torch, and Python then imports
that copy. Two constraints files keep the copy identical to the tested one:

  - the torch packages at the versions that are importable right now;
  - requirements.lock, the full set with which check_install.py passed.

The script then reports whether torch's version, CUDA build or location changed.
A changed version or CUDA build is an error: only 2.11.0 with CUDA 13.0 is tested
on this GPU.

    python scripts/molab/install.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / "requirements.lock"
PINNED = ("torch", "torchvision", "torchaudio")

STATE_CODE = f"""
import importlib.metadata as m, json, os
state = {{"packages": {{}}, "torch": None}}
for name in {PINNED!r}:
    try: state["packages"][name] = m.version(name)
    except m.PackageNotFoundError: pass
try:
    import torch
    state["torch"] = {{"version": torch.__version__, "cuda": torch.version.cuda,
                      "path": os.path.dirname(torch.__file__)}}
except Exception as err:
    state["torch_error"] = repr(err)
print(json.dumps(state))
"""


def torch_state() -> dict:
    """The torch packages as a fresh interpreter sees them (so nothing is cached)."""
    out = subprocess.run([sys.executable, "-c", STATE_CODE], capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def verdict(before: dict, after: dict, returncode: int) -> tuple[int, str]:
    """Exit code and message for the state of torch before and after the install."""
    same_build = (after["packages"] == before["packages"] and after["torch"] is not None
                  and (after["torch"]["version"], after["torch"]["cuda"])
                  == (before["torch"]["version"], before["torch"]["cuda"]))
    if returncode != 0:
        return 1, ("INSTALL FAILED (see the installer output). torch is unchanged." if same_build and
                   after["torch"]["path"] == before["torch"]["path"] else
                   "INSTALL FAILED and torch changed; report this before doing anything else.")
    if not same_build:
        return 1, "WARNING: the version or CUDA build of a torch package changed. Stop here and report this."
    build = f"torch {after['torch']['version']} (CUDA {after['torch']['cuda']})"
    if after["torch"]["path"] != before["torch"]["path"]:
        return 0, (f"install OK. {build} is the same version and CUDA build as before, but the installer added its "
                   f"own copy: Python now imports torch from {after['torch']['path']} (before: "
                   f"{before['torch']['path']}). check_install.py tests this copy on the GPU.")
    return 0, f"install OK: {build} untouched, still imported from {after['torch']['path']}."


def main() -> int:
    before = torch_state()
    if before["torch"] is None:
        print(f"torch cannot be imported ({before.get('torch_error')}); this script expects molab's preinstalled "
              "torch. Nothing done.")
        return 1
    print(f"before: {before}")

    with tempfile.TemporaryDirectory() as tmp:
        constraints = Path(tmp) / "constraints.txt"
        constraints.write_text("".join(f"{name}=={version}\n" for name, version in before["packages"].items()))
        if shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        else:
            cmd = [sys.executable, "-m", "pip", "install"]
        cmd += ["-c", str(constraints)] + (["-c", str(LOCK)] if LOCK.exists() else [])
        cmd += ["-r", str(REPO / "requirements.txt")]
        print("running:", " ".join(cmd), flush=True)
        returncode = subprocess.run(cmd).returncode

    after = torch_state()
    print(f"after:  {after}")
    code, message = verdict(before, after, returncode)
    print(message)
    return code


if __name__ == "__main__":
    sys.exit(main())
