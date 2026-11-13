"""The notebook cells in scripts/molab/README.md, run through marimo with the shell and the network faked.

molab notebooks are marimo notebooks. marimo allows each name to be defined in one
cell only and decides the run order from which cell uses which name. This test
checks that the README cells form a valid marimo notebook, that a full run issues
the expected commands, and that the GitHub token never reaches the output.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("marimo")

REPO = Path(__file__).resolve().parents[1]
README = REPO / "scripts" / "molab" / "README.md"
CLONE_DIR = "/tmp/LiDAR_seg_test"
FAKE_TOKEN = "github_pat_NOT_A_REAL_TOKEN"


def readme_cells() -> list[str]:
    return re.findall(r"```python\n(# cell \d+.*?)```", README.read_text(encoding="utf-8"), flags=re.S)


def load_notebook(folder: Path):
    """Turn the README cells into a marimo notebook file and import it."""
    blocks = "\n".join(f"```python {{.marimo}}\n{cell}```\n" for cell in readme_cells())
    (folder / "nb.md").write_text(f"---\ntitle: molab cells\n---\n\n{blocks}", encoding="utf-8")
    subprocess.run([sys.executable, "-m", "marimo", "convert", str(folder / "nb.md"), "-o", str(folder / "nb.py")],
                   check=True, capture_output=True)
    spec = importlib.util.spec_from_file_location("molab_cells_notebook", folder / "nb.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


@pytest.fixture
def world(tmp_path, monkeypatch):
    """The notebook plus a fake shell, GitHub and /tmp: commands are recorded, and a clone 'creates' the repo."""
    app = load_notebook(tmp_path)  # needs the real subprocess, so it comes before the fakes
    state = SimpleNamespace(app=app, commands=[], cloned=False, clone_fails=False)

    class FakePopen:
        def __init__(self, cmd, cwd=None, **_):
            state.commands.append((cmd, cwd))
            self.stdout = iter([f"a line that repeats the token {FAKE_TOKEN}\n"])
            self.returncode = 0
            if cmd.startswith("git clone"):
                state.cloned = not state.clone_fails
                self.returncode = 128 if state.clone_fails else 0
            elif "day1.py" in cmd:
                self.returncode = 3

        def wait(self):
            return self.returncode

    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda path: state.cloned if path == CLONE_DIR else real_isdir(path))
    monkeypatch.setattr(urllib.request, "urlopen", lambda request: SimpleNamespace(status=200))
    monkeypatch.setattr(subprocess, "Popen", FakePopen)
    monkeypatch.setenv("GITHUB_TOKEN", f"  {FAKE_TOKEN}\n")
    return state


def test_readme_has_the_four_cells():
    assert [cell.split(":")[0] for cell in readme_cells()] == ["# cell 1", "# cell 2", "# cell 3", "# cell 4"]


def test_first_run_clones_then_runs_every_cell(world, capsys):
    world.app.run()  # raises if a name is defined in two cells or the cells depend on each other in a circle
    out = capsys.readouterr().out

    commands = [cmd for cmd, _ in world.commands]
    assert commands[0].startswith("git clone https://x-access-token:") and commands[0].endswith(CLONE_DIR)
    assert len(commands) == 4 and all(cwd == CLONE_DIR for _, cwd in world.commands[1:])
    assert "git pull" in commands
    day1 = next(cmd for cmd in commands if "scripts/molab/day1.py" in cmd)
    status = next(cmd for cmd in commands if "scripts/molab/heartbeat.py status" in cmd)
    assert "--persist" in day1 and "storage" in day1
    assert "--log" in status and "storage" in status and status.endswith("/heartbeat.log")

    assert FAKE_TOKEN not in out and "***" in out
    assert "GitHub accepts the token: 200" in out
    assert "[exit code 3]" in out  # a failing command is reported


def test_later_runs_do_not_clone_again(world, capsys):
    world.cloned = True
    world.app.run()
    assert len(world.commands) == 3 and not any(cmd.startswith("git clone") for cmd, _ in world.commands)
    assert FAKE_TOKEN not in capsys.readouterr().out


def test_nothing_runs_when_the_clone_fails(world, capsys):
    world.clone_fails = True
    world.app.run()
    out = capsys.readouterr().out
    assert len(world.commands) == 1 and "[exit code 128]" in out
    assert out.count(f"not run: {CLONE_DIR} does not exist") == 3
