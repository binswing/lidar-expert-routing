"""scripts/run_history.py: the epochs of a run, read from its saved state on the disk and in the checkpoint repo."""
from __future__ import annotations

import copy
import datetime
import json
import sys
from pathlib import Path

import pytest

from scripts import _common, hf_store, run_history

START = datetime.datetime(2026, 11, 15, 5, 0, 0, tzinfo=datetime.timezone.utc)


def record(epoch: int, finished_after_s: float, seconds: float = 300.0, upload: float | None = 3.0, **more) -> dict:
    out = {"epoch": epoch, "stage": 1, "epoch_in_stage": epoch, "width": 512, "seconds": seconds,
           "data_wait_seconds": 24.0, "peak_gpu_gib": 6.71, "train_loss": 13.5 - epoch,
           "finished_utc": (START + datetime.timedelta(seconds=finished_after_s)).isoformat(timespec="seconds"), **more}
    if upload is not None:
        out["upload_seconds"] = upload
    return out


def state(records: list[dict]) -> dict:
    return {"run": "cenet-v1", "recipe_sha256": "0123456789abcdef" * 4, "recipe": {"stage_epochs": [100, 30, 30]},
            "epoch": len(records), "records": records}


# epochs 1 and 2 in one session; then 30 minutes with no training; epoch 3 in the next session
HISTORY = [record(1, 300), record(2, 603), record(3, 603 + 3 + 1800 + 300)]


def as_uploaded(records: list[dict]) -> list[dict]:
    """The repo's copy: the state is uploaded before the time of that upload is written into its last record."""
    out = copy.deepcopy(records)
    out[-1].pop("upload_seconds", None)
    return out


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A work folder and a stand-in for the checkpoint repo. Returns (work, set_local, set_repo, downloads)."""
    work, repo, downloads = tmp_path / "work", tmp_path / "repo", []

    def put(folder: Path, records: list[dict] | None) -> None:
        path = folder / "cenet-v1" / "state.json"
        if records is None:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state(records)), encoding="utf-8")

    def download(kind: str, path_in_repo: str, local_dir: Path) -> Path:
        assert kind == "checkpoints"
        downloads.append(Path(local_dir))
        target = Path(local_dir) / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / path_in_repo).read_bytes())
        return target

    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix()
                                                                 for p in repo.rglob("*") if p.is_file()))
    monkeypatch.setattr(hf_store, "download", download)
    return work, lambda records: put(work, records), lambda records: put(repo, records), downloads


def run(monkeypatch, work: Path, *more: str) -> int:
    monkeypatch.setattr(sys, "argv", ["run_history.py", "--run", "cenet-v1", "--work", str(work), *more])
    return _common.run_masked(run_history.main)


def test_the_history_is_printed_and_the_repo_agrees(world, monkeypatch, capsys):
    work, set_local, set_repo, downloads = world
    set_local(HISTORY)
    set_repo(as_uploaded(HISTORY))
    before = (work / "cenet-v1" / "state.json").read_bytes()
    assert run(monkeypatch, work) == 0
    out = capsys.readouterr().out
    assert "=== run cenet-v1: 3 epochs done of 160 (recipe 0123456789ab) ===" in out
    lines = [line for line in out.splitlines() if line.startswith("epoch ")]
    assert len(lines) == 3
    assert lines[0] == ("epoch   1 | stage 1 (64 x 512),   1 in stage |   5.0 min | data wait 0.4 min | 6.7 GiB | "
                        "train loss 12.500 | upload 3 s | finished 2026-11-15 05:05:00 UTC")
    assert out.count("without training") == 1                              # only the pause before epoch 3 is a break
    assert "-- 30 min without training between epochs 2 and 3: a restart or a new session --" in out
    assert "stage 1: 3 epochs, median 5.0 min per epoch with its upload, 0.3 h in all" in out
    assert "checkpoint repo: holds the same 3 epochs as the local disk." in out
    assert (work / "cenet-v1" / "state.json").read_bytes() == before       # the running job's file is not touched
    assert downloads and all(work not in (folder, *folder.parents) for folder in downloads)


def test_a_new_session_shows_the_history_from_the_repo(world, monkeypatch, capsys):
    work, _, set_repo, _ = world
    set_repo(as_uploaded(HISTORY))
    assert run(monkeypatch, work) == 0
    out = capsys.readouterr().out
    assert len([line for line in out.splitlines() if line.startswith("epoch ")]) == 3
    assert "holds these 3 epochs. No state on the local disk" in out
    assert not (work / "cenet-v1").exists()


def test_a_repo_that_is_one_epoch_behind_is_reported_not_failed(world, monkeypatch, capsys):
    work, set_local, set_repo, _ = world
    set_local(HISTORY)
    set_repo(as_uploaded(HISTORY[:2]))
    assert run(monkeypatch, work) == 0
    assert "checkpoint repo: 1 epoch(s) behind the local disk (it holds 2)" in capsys.readouterr().out


def test_a_second_writer_is_detected(world, monkeypatch, capsys):
    work, set_local, set_repo, _ = world
    set_local(HISTORY)
    other = [*HISTORY[:2], record(3, 910)]                                 # another process finished its own epoch 3
    set_repo(as_uploaded(other))
    assert run(monkeypatch, work) == 1
    assert "WARNING: the local disk and the checkpoint repo disagree from epoch 3 on." in capsys.readouterr().out
    set_repo(as_uploaded([*HISTORY, record(4, 4000)]))                     # same history, but the repo has more
    assert run(monkeypatch, work) == 1
    assert "WARNING: the checkpoint repo is 1 epoch(s) ahead of the local disk." in capsys.readouterr().out


def test_nothing_found_and_local_only(world, monkeypatch, capsys):
    work, set_local, _, downloads = world
    assert run(monkeypatch, work) == 1
    assert "Nothing has been trained under this name." in capsys.readouterr().out
    set_local(HISTORY)
    assert run(monkeypatch, work) == 0
    assert "checkpoint repo: has NO state for this run" in capsys.readouterr().out
    assert run(monkeypatch, work, "--no-repo") == 0
    assert "checkpoint repo" not in capsys.readouterr().out and downloads == []


def test_records_of_the_voxel_expert_have_no_stage(world, monkeypatch, capsys):
    """scripts/train_spunet.py writes records without stage, width or loss."""
    work, set_local, _, _ = world
    plain = [{"epoch": n, "seconds": 306.0, "iterations": 1269, "data_wait_seconds": 6.0, "peak_gpu_gib": 12.2,
              "finished_utc": (START + datetime.timedelta(seconds=310 * n)).isoformat(timespec="seconds"),
              "upload_seconds": 4.0} for n in (1, 2)]
    path = work / "cenet-v1" / "state.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"run": "x", "recipe_sha256": "f" * 64, "recipe": {"epochs": 50}, "epoch": 2,
                                "records": plain}), encoding="utf-8")
    assert run(monkeypatch, work, "--no-repo") == 0
    out = capsys.readouterr().out
    assert "2 epochs done of 50" in out and "without training" not in out
    assert "epoch   2 |   5.1 min | data wait 0.1 min | 12.2 GiB | upload 4 s | finished 2026-11-15 05:10:20 UTC" in out
    assert "all epochs: 2 epochs, median 5.2 min per epoch with its upload, 0.2 h in all" in out
