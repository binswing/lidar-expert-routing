"""Install requirements.txt without touching the preinstalled torch.

molab ships a torch build for the Blackwell GPU (2.11.0+cu130). A dependency could
make the installer swap it for the default PyPI build, which does not support this
GPU. So the exact installed torch (and torchvision/torchaudio, if present) is pinned
in a constraints file: the install then either keeps them or fails loudly.

    python scripts/molab/install.py
"""
from __future__ import annotations

import importlib.metadata as metadata
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PINNED = ("torch", "torchvision", "torchaudio")


def installed() -> dict[str, str]:
    """Versions as seen by a fresh interpreter (so the answer is not cached)."""
    code = ("import importlib.metadata as m, json\n"
            f"names = {PINNED!r}\n"
            "out = {}\n"
            "for n in names:\n"
            "    try: out[n] = m.version(n)\n"
            "    except m.PackageNotFoundError: pass\n"
            "print(json.dumps(out))")
    import json

    return json.loads(subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout)


def main() -> int:
    before = installed()
    if "torch" not in before:
        print("torch is not installed; this script expects molab's preinstalled torch. Nothing done.")
        return 1
    print(f"before: {before}")

    with tempfile.TemporaryDirectory() as tmp:
        constraints = Path(tmp) / "constraints.txt"
        constraints.write_text("".join(f"{name}=={version}\n" for name, version in before.items()))
        if shutil.which("uv"):
            cmd = ["uv", "pip", "install", "--python", sys.executable]
        else:
            cmd = [sys.executable, "-m", "pip", "install"]
        cmd += ["-c", str(constraints), "-r", str(REPO / "requirements.txt")]
        print("running:", " ".join(cmd))
        code = subprocess.run(cmd).returncode

    after = installed()
    print(f"after:  {after}")
    if code != 0:
        print("INSTALL FAILED (see the installer output above). torch was not replaced." if after == before
              else "INSTALL FAILED and the torch packages changed; tell Claude before doing anything else.")
        return 1
    if after != before:
        print("WARNING: a torch package changed. Stop here and report this.")
        return 1
    print("install OK: torch untouched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
