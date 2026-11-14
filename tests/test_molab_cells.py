"""The notebook cells in scripts/molab/README.md, run through marimo with the shell and the network faked.

molab notebooks are marimo notebooks. marimo allows each name to be defined in one
cell only and decides the run order from which cell uses which name. This test
checks that the README cells form a valid marimo notebook, that a full run issues
the expected commands in a workable order, and that no secret reaches the output.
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
SECRETS = {"GITHUB_TOKEN": "github_pat_NOT_A_REAL_TOKEN", "HF_TOKEN": "hf_NOT_A_REAL_TOKEN",
           "KITTI_VELODYNE_URL": "https://example.org/not/the/real/link.zip"}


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

    class FakeProcess:
        def __init__(self, cmd, cwd):
            state.commands.append((cmd, cwd))
            self.stdout = iter(["a line that repeats the secrets " + " ".join(SECRETS.values()) + "\n"])
            self.returncode = 0
            if cmd.startswith("git clone"):
                state.cloned = not state.clone_fails
                self.returncode = 128 if state.clone_fails else 0
            elif cmd != "git pull" and "install.py" not in cmd:
                self.returncode = 3                        # every command of the current task (cell 4) fails

        def wait(self):
            return self.returncode

    real_popen = subprocess.Popen

    def fake_popen(cmd, *args, **kwargs):
        """Fake only the notebook's own shell commands. Libraries start processes too: on molab
        marimo imports matplotlib, which runs `fc-list` to find fonts. Those stay real."""
        if isinstance(cmd, str) and kwargs.get("shell"):
            return FakeProcess(cmd, kwargs.get("cwd"))
        return real_popen(cmd, *args, **kwargs)

    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda path: state.cloned if path == CLONE_DIR else real_isdir(path))
    monkeypatch.setattr(urllib.request, "urlopen", lambda request: SimpleNamespace(status=200))
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    for name, value in SECRETS.items():
        monkeypatch.setenv(name, f"  {value}\n")
    return state


def test_readme_has_the_five_cells():
    assert [cell.split(":")[0] for cell in readme_cells()] == ["# cell 1", "# cell 2", "# cell 3", "# cell 4", "# cell 5"]


def test_first_run_clones_then_runs_every_cell(world, capsys):
    world.app.run()  # raises if a name is defined in two cells or the cells depend on each other in a circle
    out = capsys.readouterr().out

    commands = [cmd for cmd, _ in world.commands]
    assert commands[0].startswith("git clone https://x-access-token:") and commands[0].endswith(CLONE_DIR)
    assert all(cwd == CLONE_DIR for _, cwd in world.commands[1:])
    assert commands.count("git pull") == 1
    install = next(i for i, cmd in enumerate(commands) if cmd.endswith("scripts/molab/install.py"))
    task = [i for i, cmd in enumerate(commands) if i > 0 and cmd != "git pull" and i != install]
    assert task and min(task) > install                    # cell 4 runs after the install of cell 3

    for secret in SECRETS.values():                        # no secret reaches the output
        assert secret not in out
    assert "***" in out
    assert "GitHub accepts the token: 200" in out
    assert "[exit code 3]" in out                          # a failing command is reported


def test_only_the_notebook_commands_are_faked(world):
    """What failed on molab on 13 Nov: a library started a process (a list, not a shell string) during the run."""
    assert subprocess.check_output([sys.executable, "-c", "print('real')"]).strip() == b"real"
    assert world.commands == []                            # not recorded as a notebook command
    world.app.run()
    assert world.commands and all(isinstance(cmd, str) for cmd, _ in world.commands)


def test_later_runs_do_not_clone_again(world, capsys):
    world.cloned = True
    world.app.run()
    assert world.commands and not any(cmd.startswith("git clone") for cmd, _ in world.commands)
    assert SECRETS["GITHUB_TOKEN"] not in capsys.readouterr().out


def test_nothing_runs_when_the_clone_fails(world, capsys):
    world.clone_fails = True
    world.app.run()
    out = capsys.readouterr().out
    assert len(world.commands) == 1 and "[exit code 128]" in out
    assert out.count(f"not run: {CLONE_DIR} does not exist") >= 3
