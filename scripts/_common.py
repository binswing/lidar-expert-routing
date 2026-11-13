"""Small helpers shared by the scripts."""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def load_dotenv(path: Path = REPO / ".env") -> None:
    """Read KEY=VALUE lines from the git-ignored .env into os.environ (existing values win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


SECRET_VARIABLES = ("GITHUB_TOKEN", "HF_TOKEN", "KITTI_VELODYNE_URL")


def mask_secrets(text: str) -> str:
    """Replace the value of every secret environment variable with *** before text is printed or saved."""
    for name in SECRET_VARIABLES:
        value = os.environ.get(name, "").strip()
        if value:
            text = text.replace(value, f"***{name}***")
    return text


def results_dir(name: str) -> Path:
    path = RESULTS / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1)
        f.write("\n")
