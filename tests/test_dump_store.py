"""Storing expert outputs in the outputs repo and bringing them back (docs/PLAN.md §5.3).

protocol/dump_store.py, scripts/pack_dumps.py and scripts/restore_dumps.py, on tiny
made-up outputs and a folder that stands in for the Hugging Face repo.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from protocol import dump_store, dumps, splits
from scripts import _common, hf_store, pack_dumps, restore_dumps

DEV_FRAMES = 1101                                   # sequence 06 = router_dev
SOURCE = {"untrained": False, "checkpoint_sha256": "ab" * 32, "epoch": 50, "recipe_sha256": "cd" * 32}


def random_logp(rng: np.random.Generator, n: int) -> np.ndarray:
    logits = rng.normal(0, 4, (n, dumps.NUM_CLASSES))
    return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))


def make_outputs(root: Path, expert: str, sequence: int = 6, frames: int = DEV_FRAMES, source: dict = SOURCE,
                 says: int = 8) -> None:
    """Tiny scans (3 to 7 points, all labelled road) under root/data and the expert's outputs under root/dumps.

    The expert's most likely class is train id `says` for every point: 8 is road, so the default agrees with the labels.
    """
    rng = np.random.default_rng(sequence)
    scans = dumps.scan_path(root / "data", sequence, 0).parent
    labels = scans.parent / "labels"
    scans.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    assert dumps.claim(root / "dumps", expert, source) is None
    for frame in range(frames):
        n = 3 + frame % 5
        np.zeros((n, 4), dtype="<f4").tofile(scans / f"{frame:06d}.bin")
        np.full(n, 40, dtype="<u4").tofile(labels / f"{frame:06d}.label")     # raw SemanticKITTI label 40 = road
        logits = rng.normal(0, 4, (n, dumps.NUM_CLASSES))
        logits[:, says] += 30
        extras = {name: rng.random(n) < 0.5 for name in dumps.EXTRAS[expert]}
        dumps.write_frame(root / "dumps", expert, sequence, frame,
                          logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)), extras=extras)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Returns (tmp, repo folder, list of commits). The four hf_store calls the scripts use go to the folder."""
    repo, commits = tmp_path / "repo", []
    repo.mkdir()

    def upload(kind, files):
        assert kind == "outputs"
        commits.append(sorted(files))
        for name, path in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, repo / name)

    def download(kind, path_in_repo, local_dir):
        assert kind == "outputs"
        target = Path(local_dir) / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo / path_in_repo, target)
        return target

    monkeypatch.setattr(hf_store, "check", lambda kind, write=True: {"repo": "someone/fake", "type": "dataset",
                                                                     "private": True, "writable": write or None})
    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix()
                                                                 for p in repo.rglob("*") if p.is_file()))
    monkeypatch.setattr(hf_store, "upload", upload)
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    return tmp_path, repo, commits


def run(module, monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [module.__name__, *map(str, argv)])
    return _common.run_masked(module.main)


def pack(monkeypatch, tmp: Path, expert: str = "spunet", *more) -> int:
    return run(pack_dumps, monkeypatch, "--expert", expert, "--roles", "router_dev", "--dumps", tmp / "dumps",
               "--data-root", tmp / "data", "--out", tmp / "shards", "--workers", 3, *more)


def same_files(a: Path, b: Path, expert: str, sequence: int = 6, frames: int = DEV_FRAMES) -> bool:
    for frame in range(frames):
        for extra in (None, *dumps.EXTRAS[expert]):
            x, y = (np.load(dumps.frame_path(root, expert, sequence, frame, extra=extra)) for root in (a, b))
            if x.dtype != y.dtype or not np.array_equal(x, y):
                return False
    return True


# ---------------------------------------------------------------------------- the shard format

def test_a_shard_gives_back_every_frame_bit_for_bit(tmp_path):
    rng = np.random.default_rng(0)
    logps = [dumps.to_fp16(random_logp(rng, n)) for n in (4, 1, 7)]
    flags = [rng.random(len(logp)) < 0.5 for logp in logps]
    path = tmp_path / dump_store.shard_name("cenet", 6, 3)
    dump_store.write_shard(path, 6, range(300, 303), logps, {"lost_pixel": flags})
    shard = dump_store.read_shard(path)
    assert shard["frames"].tolist() == [300, 301, 302] and shard["points"].tolist() == [4, 1, 7]
    assert dump_store.extra_names(shard) == ["lost_pixel"]
    for index, (logp, flag) in enumerate(zip(logps, flags)):
        stored, extras = dump_store.frame_of(shard, index)
        assert stored.dtype == np.float16 and np.array_equal(stored, logp)
        assert extras["lost_pixel"].dtype == bool and np.array_equal(extras["lost_pixel"], flag)


def test_the_plan_covers_router_side_sequences_in_runs_of_100():
    plan = dump_store.shard_plan(6)
    assert len(plan) == 12 and plan[0] == (0, range(0, 100)) and plan[-1] == (11, range(1100, 1101))
    assert dump_store.sequences() == [6, 9, 10] and dump_store.sequences(["router_dev"]) == [6]
    assert sum(len(frames) for s in dump_store.sequences() for _, frames in dump_store.shard_plan(s)) == 2792 + 1101


@pytest.mark.parametrize("sequence", [7, 8])            # expert_train, final_eval
def test_other_sequences_are_never_stored(tmp_path, sequence):
    with pytest.raises(dump_store.StoreError, match="stored for"):
        dump_store.shard_plan(sequence)
    with pytest.raises(dump_store.StoreError, match="stored for"):
        dump_store.write_shard(tmp_path / "x.npz", sequence, range(1), [dumps.to_fp16(random_logp(np.random.default_rng(0), 3))])
    with pytest.raises(dump_store.StoreError, match="stored for"):
        dump_store.sequences(["final_eval"])


def test_a_shard_takes_only_outputs_in_the_stored_form(tmp_path):
    good = dumps.to_fp16(random_logp(np.random.default_rng(0), 5))
    with pytest.raises(dump_store.StoreError, match="float16"):
        dump_store.write_shard(tmp_path / "a.npz", 6, range(1), [good.astype(np.float32)])
    with pytest.raises(dump_store.StoreError, match="sums differ"):
        dump_store.write_shard(tmp_path / "b.npz", 6, range(1), [np.zeros((5, 19), dtype=np.float16)])
    with pytest.raises(dump_store.StoreError, match="outputs for"):
        dump_store.write_shard(tmp_path / "c.npz", 6, range(2), [good])
    with pytest.raises(dump_store.StoreError, match="one value per point"):
        dump_store.write_shard(tmp_path / "d.npz", 6, range(1), [good], {"lost_pixel": [np.zeros(4, dtype=bool)]})
    assert not list(tmp_path.glob("*.npz"))


# ---------------------------------------------------------------------------- pack and restore

def test_pack_then_restore_gives_back_every_file_bit_for_bit(world, monkeypatch, capsys):
    tmp, repo, commits = world
    make_outputs(tmp, "spunet")
    assert pack(monkeypatch, tmp) == 0
    out = capsys.readouterr().out
    assert "packed 12 shards (0 already there, skipped): 1101 frames" in out
    assert "alignment test on 10 sample frames: passed" in out
    assert "router_train NOT complete, router_dev complete" in out
    assert commits[0] == ["spunet/source.json"] and commits[-1] == ["spunet/manifest.json"]
    assert commits[1:-1] == [[f"spunet/seq06/shard{k:03d}.json", f"spunet/seq06/shard{k:03d}.npz"] for k in range(12)]
    assert not list((tmp / "shards").rglob("*.npz"))                       # uploaded shards leave the local disk
    manifest = json.loads((repo / "spunet" / "manifest.json").read_text())
    assert manifest["source"] == SOURCE and manifest["roles_complete"] == {"router_train": False, "router_dev": True}
    assert manifest["sequences"]["06"]["frames"] == DEV_FRAMES and [d["frames"] for d in manifest["shards"]] == [100] * 11 + [1]

    # another session: nothing on its disk but the repo
    args = ("--experts", "spunet", "--roles", "router_dev", "--workers", 3)
    assert run(restore_dumps, monkeypatch, *args, "--out", tmp / "restored") == 0
    assert "every frame present with the point count of the manifest" in capsys.readouterr().out
    assert same_files(tmp / "dumps", tmp / "restored", "spunet")
    assert json.loads((tmp / "restored" / "spunet" / "source.json").read_text()) == SOURCE
    assert not list((tmp / "restored" / "_shards").rglob("*.npz"))         # downloaded shards are deleted once used
    assert run(restore_dumps, monkeypatch, *args, "--out", tmp / "restored") == 0
    assert "0 of 12 shards used now (12 already restored)" in capsys.readouterr().out

    # the check used on molab: compare the repo's copy with the outputs on the disk, writing nothing
    assert run(restore_dumps, monkeypatch, *args, "--out", tmp / "scratch", "--compare-with", tmp / "dumps", "--no-write") == 0
    out = capsys.readouterr().out
    assert "1101 frames, 0 differ" in out and "comparison: PASSED" in out and "nothing written" in out
    assert not (tmp / "scratch" / "spunet").exists()


def test_an_interrupted_upload_is_finished_by_the_next_call(world, monkeypatch, capsys):
    tmp, repo, commits = world
    make_outputs(tmp, "spunet")
    working_upload = hf_store.upload

    def breaking_upload(kind, files):
        if dump_store.shard_name("spunet", 6, 5) in files:
            raise ConnectionError("the session ended")
        working_upload(kind, files)

    monkeypatch.setattr(hf_store, "upload", breaking_upload)
    assert pack(monkeypatch, tmp) == 1
    assert len(commits) == 1 + 5 and not (repo / "spunet" / "manifest.json").exists()
    assert run(restore_dumps, monkeypatch, "--experts", "spunet", "--roles", "router_dev", "--out", tmp / "early") == 1
    assert "has no manifest for spunet" in capsys.readouterr().out

    monkeypatch.setattr(hf_store, "upload", working_upload)
    shutil.rmtree(tmp / "shards")                                          # the next session starts with an empty disk
    assert pack(monkeypatch, tmp) == 0
    assert "packed 7 shards (5 already there, skipped): 601 frames" in capsys.readouterr().out
    assert len(commits) == 1 + 12 + 1                                      # the source is not uploaded a second time
    assert json.loads((repo / "spunet" / "manifest.json").read_text())["roles_complete"]["router_dev"] is True
    assert pack(monkeypatch, tmp) == 0                                     # a third call has nothing left to do
    assert "packed 0 shards (12 already there, skipped)" in capsys.readouterr().out


def test_the_extra_arrays_of_the_range_expert_travel_with_its_outputs(world, monkeypatch, capsys):
    tmp, repo, _ = world
    make_outputs(tmp, "cenet")
    assert pack(monkeypatch, tmp, "cenet") == 0
    assert json.loads((repo / "cenet" / "seq06" / "shard000.json").read_text())["extras"] == ["lost_pixel"]
    assert run(restore_dumps, monkeypatch, "--experts", "cenet", "--roles", "router_dev", "--out", tmp / "restored") == 0
    assert same_files(tmp / "dumps", tmp / "restored", "cenet")
    assert np.load(dumps.frame_path(tmp / "restored", "cenet", 6, 17, extra="lost_pixel")).dtype == bool
    # a restored folder without one of the flag files is not accepted
    dumps.frame_path(tmp / "restored", "cenet", 6, 17, extra="lost_pixel").unlink()
    (tmp / "restored" / "cenet" / "sequences" / "06" / ".shard000.restored").unlink()
    assert restore_dumps.check_on_disk(tmp / "restored", "cenet",
                                       json.loads((repo / "cenet" / "manifest.json").read_text())["shards"])


def test_local_shards_work_without_the_repo(world, monkeypatch, capsys):
    tmp, repo, commits = world
    make_outputs(tmp, "spunet")
    assert pack(monkeypatch, tmp, "spunet", "--no-upload") == 0
    assert "(NOT uploaded)" in capsys.readouterr().out and commits == [] and not list(repo.iterdir())
    assert len(list((tmp / "shards" / "spunet" / "seq06").glob("*.npz"))) == 12
    assert run(restore_dumps, monkeypatch, "--experts", "spunet", "--roles", "router_dev", "--shards", tmp / "shards",
               "--out", tmp / "restored") == 0
    assert same_files(tmp / "dumps", tmp / "restored", "spunet")
    assert len(list((tmp / "shards" / "spunet" / "seq06").glob("*.npz"))) == 12   # local shards are never deleted


# ---------------------------------------------------------------------------- a later session reuses what is stored

def test_stored_says_whether_the_repo_holds_the_outputs_of_a_checkpoint(world, monkeypatch):
    tmp, _, _ = world
    sha = SOURCE["checkpoint_sha256"]
    assert restore_dumps.stored("spunet", sha, ["router_dev"]) is False               # an empty repo
    make_outputs(tmp, "spunet")
    assert pack(monkeypatch, tmp) == 0
    assert restore_dumps.stored("spunet", sha, ["router_dev"]) is True
    assert restore_dumps.stored("spunet", sha, ["router_train", "router_dev"]) is False   # router_train is not there
    assert restore_dumps.stored("spunet", sha, ["router_dev", "final_eval"]) is False     # never stored
    assert restore_dumps.stored("spunet", "ef" * 32, ["router_dev"]) is False             # another checkpoint
    assert restore_dumps.stored("cenet", sha, ["router_dev"]) is False                    # another expert


@pytest.mark.parametrize("expert", ["spunet", "cenet"])
def test_an_output_script_takes_stored_outputs_instead_of_computing_them_again(world, monkeypatch, capsys, expert):
    """What a restarted notebook does: the cell that wrote the outputs runs again, on an empty disk."""
    import importlib

    from experts import upstream
    from protocol import compact

    script = importlib.import_module(f"scripts.dump_{expert}")
    tmp, _, _ = world
    monkeypatch.setattr(upstream, "use", lambda name: tmp / "no-upstream-code")   # computing would need it, and torch
    run_dir = tmp / "work" / "tiny"
    checkpoint = run_dir / ("model/model_last.pth" if expert == "spunet" else "stage3/SENet")
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(f"the weights of {expert}".encode())
    state = ({"epoch": 50, "recipe": {"epochs": 50}} if expert == "spunet" else
             {"epoch": 160, "recipe": {"stage_epochs": [100, 30, 30]}})
    (run_dir / "state.json").write_text(json.dumps({**state, "recipe_sha256": "cd" * 32}))

    # an earlier session wrote this checkpoint's outputs and stored them
    make_outputs(tmp, expert, source={**SOURCE, "checkpoint_sha256": compact.sha256_of(checkpoint)})
    assert pack(monkeypatch, tmp, expert) == 0
    capsys.readouterr()

    assert run(script, monkeypatch, "--run", "tiny", "--work", tmp / "work", "--roles", "router_dev",
               "--data-root", tmp / "data", "--out", tmp / "session2", "--reuse-stored") == 0
    out = capsys.readouterr().out
    assert "restoring them instead of computing them again" in out and "restore: OK" in out
    assert same_files(tmp / "dumps", tmp / "session2", expert)                    # bit for bit what was stored


# ---------------------------------------------------------------------------- what is refused

def test_outputs_that_must_not_be_stored_are_refused(world, monkeypatch, capsys):
    tmp, repo, commits = world
    assert pack(monkeypatch, tmp) == 1                                     # nothing written yet
    assert "no spunet outputs under" in capsys.readouterr().out

    make_outputs(tmp, "spunet")
    with pytest.raises(SystemExit):                                        # final_eval is not a choice
        run(pack_dumps, monkeypatch, "--expert", "spunet", "--roles", "final_eval")
    capsys.readouterr()

    source_file = tmp / "dumps" / "spunet" / "source.json"
    source_file.write_text(json.dumps({**SOURCE, "untrained": True, "checkpoint_sha256": None}))
    assert pack(monkeypatch, tmp) == 1
    assert "untrained weights" in capsys.readouterr().out
    source_file.write_text(json.dumps(SOURCE))

    victim = dumps.frame_path(tmp / "dumps", "spunet", 6, 640)
    saved = victim.read_bytes()
    victim.unlink()
    assert pack(monkeypatch, tmp) == 1
    assert "1 of 1101 frames have no spunet output" in capsys.readouterr().out
    np.save(victim, np.load(dumps.frame_path(tmp / "dumps", "spunet", 6, 641)))   # the neighbour's rows: wrong count
    assert pack(monkeypatch, tmp) == 1
    out = capsys.readouterr().out
    assert "06/000640" in out and "rows but the scan has" in out
    # the shards before the bad frame are in the repo; its own shard and the manifest are not
    assert sorted(p.name for p in (repo / "spunet" / "seq06").glob("*.npz")) == [f"shard{k:03d}.npz" for k in range(6)]
    assert not (repo / "spunet" / "manifest.json").exists()
    victim.write_bytes(saved)

    # the repo holds another checkpoint's outputs: nothing more is uploaded
    (repo / "spunet" / "source.json").write_text(json.dumps({**SOURCE, "checkpoint_sha256": "ef" * 32, "epoch": 49}))
    before = len(commits)
    assert pack(monkeypatch, tmp) == 1
    assert "outputs of another checkpoint (epoch 49" in capsys.readouterr().out
    assert len(commits) == before


def test_outputs_that_fail_the_alignment_test_are_not_stored(world, monkeypatch, capsys):
    """Well-formed outputs that do not match the labels: rows in the wrong order would look like this."""
    tmp, repo, commits = world
    make_outputs(tmp, "spunet", says=0)                                    # says car where the labels say road
    assert pack(monkeypatch, tmp) == 1
    out = capsys.readouterr().out
    assert "the alignment test failed on 10 sample frames" in out and "0.0% of the labelled points" in out
    assert commits == [] and not list(repo.iterdir())


def test_restore_refuses_what_it_cannot_trust(world, monkeypatch, capsys):
    tmp, repo, _ = world
    make_outputs(tmp, "spunet")
    assert pack(monkeypatch, tmp) == 0
    capsys.readouterr()
    args = ("--experts", "spunet", "--workers", 3)

    assert run(restore_dumps, monkeypatch, *args, "--out", tmp / "a") == 1          # router_train was never stored
    assert "do not cover all of ['router_train']" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        run(restore_dumps, monkeypatch, *args, "--roles", "final_eval")
    capsys.readouterr()

    assert dumps.claim(tmp / "b", "spunet", {**SOURCE, "checkpoint_sha256": "ef" * 32}) is None
    assert run(restore_dumps, monkeypatch, *args, "--roles", "router_dev", "--out", tmp / "b") == 1
    assert "holds outputs of another checkpoint" in capsys.readouterr().out

    # one changed value on the packing machine's disk is found by the comparison
    victim = dumps.frame_path(tmp / "dumps", "spunet", 6, 205)
    changed = np.load(victim)
    changed[0, 0] = np.nextafter(changed[0, 0], np.float16(0))
    np.save(victim, changed)
    assert run(restore_dumps, monkeypatch, *args, "--roles", "router_dev", "--out", tmp / "c",
               "--compare-with", tmp / "dumps", "--no-write") == 1
    out = capsys.readouterr().out
    assert "1101 frames, 1 differ" in out and "comparison: FAILED" in out

    # a damaged shard in the repo is not restored
    shard = repo / "spunet" / "seq06" / "shard004.npz"
    data = bytearray(shard.read_bytes())
    data[-40] ^= 1
    shard.write_bytes(bytes(data))
    assert run(restore_dumps, monkeypatch, *args, "--roles", "router_dev", "--out", tmp / "d") == 1
    assert "sha256 differs from the manifest" in capsys.readouterr().out


def test_options_that_make_no_sense_are_refused(world, monkeypatch):
    tmp, _, _ = world
    with pytest.raises(SystemExit):
        run(restore_dumps, monkeypatch, "--experts", "spunet", "--no-write")
    with pytest.raises(SystemExit):
        run(restore_dumps, monkeypatch, "--experts", "spunet", "--out", tmp / "x", "--compare-with", tmp / "x")


def test_expert_train_outputs_cannot_come_back_either(tmp_path):
    stored = dumps.to_fp16(random_logp(np.random.default_rng(0), 4))
    with pytest.raises(splits.ProtocolError):
        dumps.write_stored(tmp_path, "spunet", 7, 0, stored)
