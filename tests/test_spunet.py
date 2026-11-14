"""The voxel expert: config changes, per-point outputs, and one tiny training run (docs/PLAN.md §5.1).

These tests need torch, spconv and the patched Pointcept checkout
(`python -m experts.upstream`); without them they are skipped. The last test also
needs a GPU. All data here is synthetic.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import synthetic_scans as synthetic  # tests/synthetic_scans.py; pytest puts this folder on the import path
from experts import spunet, upstream
from protocol import class_weights, dumps

torch = pytest.importorskip("torch")
pytest.importorskip("spconv")
if not (upstream.folder("pointcept") / ".git").exists():
    pytest.skip("no Pointcept checkout; run `python -m experts.upstream`", allow_module_level=True)

REPO = Path(__file__).resolve().parents[1]
FOLDER = upstream.use("pointcept")

from pointcept.datasets.transform import Compose  # noqa: E402
from pointcept.utils.config import Config  # noqa: E402


def upstream_config():
    return Config.fromfile(str(FOLDER / spunet.UPSTREAM_CONFIG))


def plain(value):
    """Config values as plain Python data, so that they can be compared."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def test_the_config_differs_from_upstream_only_where_the_plan_says(tmp_path):
    ours, theirs = spunet.build_config(FOLDER, tmp_path / "data", tmp_path / "run"), upstream_config()

    # item 1: split
    assert ours.data.train.split == "expert_train" and theirs.data.train.split == "train"
    assert ours.data.train.data_root == str(tmp_path / "data")
    # item 2: the clip box, and nothing else in the training transforms
    ours_t, theirs_t = plain(ours.data.train.transform), plain(theirs.data.train.transform)
    different = [(a, b) for a, b in zip(ours_t, theirs_t, strict=True) if a != b]
    assert different == [({"type": "PointClip", "point_cloud_range": list(spunet.CLIP_BOX)},
                          {"type": "PointClip", "point_cloud_range": list(spunet.UPSTREAM_CLIP_BOX)})]
    # item 3: no validation, no test, no evaluator hooks
    assert ours.evaluate is False and theirs.evaluate is True
    assert "val" not in ours.data and "test" not in ours.data and "test" not in ours
    hooks = [h["type"] for h in ours.hooks]
    assert hooks == spunet.KEPT_HOOKS + [spunet.SESSION_HOOK]
    assert {"SemSegEvaluator", "PreciseEvaluator"} <= {h["type"] for h in theirs.hooks}
    assert ours.enable_wandb is False
    # item 4: class weights
    assert ours.model.criteria[0]["weight"] == class_weights.log_weights("expert_train")
    assert plain(ours.model.backbone) == plain(theirs.model.backbone)
    assert {k: v for k, v in plain(ours.model.criteria[0]).items() if k != "weight"} == \
           {k: v for k, v in plain(theirs.model.criteria[0]).items() if k != "weight"}
    # item 7 and everything that must stay as upstream has it
    for key in ("batch_size", "epoch", "eval_epoch", "mix_prob", "enable_amp", "amp_dtype", "clip_grad",
                "gradient_accumulation_steps", "sync_bn", "param_dicts"):
        assert ours[key] == theirs[key], key
    assert plain(ours.optimizer) == plain(theirs.optimizer) and plain(ours.scheduler) == plain(theirs.scheduler)
    assert (ours.batch_size, ours.epoch, ours.seed) == (12, 50, 0)


def test_the_clip_box_cannot_clamp_a_stored_point():
    from protocol import compact

    reach = compact.MAX_ABS_M * 2 ** 0.5        # the farthest a stored point can get after a rotation about z
    assert all(low < -reach for low in spunet.CLIP_BOX[:3]) and all(high > reach for high in spunet.CLIP_BOX[3:])


def test_the_dump_transform_is_upstreams_validation_transform_without_labels():
    theirs = [step for step in plain(upstream_config().data.val.transform) if step["type"] != "Copy"]
    ours = plain(spunet.dump_transform())
    assert [step["type"] for step in ours] == [step["type"] for step in theirs]
    for a, b in zip(ours, theirs):
        if a["type"] == "PointClip":
            assert a["point_cloud_range"] == list(spunet.CLIP_BOX)
        elif a["type"] == "Collect":
            assert set(a["keys"]) == set(b["keys"]) - {"segment", "origin_segment"} and a["feat_keys"] == b["feat_keys"]
        else:
            assert a == b


class VoxelHash(torch.nn.Module):
    """A stand-in for the network: the class of a voxel is a fixed function of the voxel's grid position."""

    def forward(self, inputs):
        grid = inputs["grid_coord"]
        klass = (grid[:, 0] + 3 * grid[:, 1] + 7 * grid[:, 2]) % dumps.NUM_CLASSES
        return {"seg_logits": 20.0 * torch.nn.functional.one_hot(klass, dumps.NUM_CLASSES).float()}


def test_every_point_gets_the_output_of_its_own_voxel():
    """The alignment of rows and points, checked exactly: no trained model is needed for this."""
    rng = np.random.default_rng(0)
    points, _ = synthetic.scan(rng, rows=32, columns=720)
    points = points[rng.permutation(len(points))]                  # the order of a scan's points is arbitrary
    sample = spunet.voxelize(points, Compose(spunet.dump_transform()), seed=5)
    assert len(sample["inverse"]) == len(points) and len(sample["coord"]) < len(points)   # several points share a voxel

    logp = spunet.point_log_probabilities(VoxelHash(), sample, device="cpu")
    grid = np.floor(points[:, :3] / np.array(spunet.GRID_SIZE)).astype(int)
    grid -= grid.min(axis=0)
    expected = (grid[:, 0] + 3 * grid[:, 1] + 7 * grid[:, 2]) % dumps.NUM_CLASSES
    assert logp.shape == (len(points), 19) and logp.dtype == np.float32
    assert np.array_equal(logp.argmax(axis=1), expected)
    assert dumps.check_frame(dumps.to_fp16(logp), len(points))["problems"] == []

    again = spunet.voxelize(points, Compose(spunet.dump_transform()), seed=5)   # same frame, same result
    assert all(torch.equal(sample[key], again[key]) for key in sample)


def run(script: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "ignore", str(REPO / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ, "PYTHONUNBUFFERED": "1"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_train_stop_resume_then_dump_and_check(tmp_path):
    """The real launcher on a few synthetic scans: one epoch, stop, continue, outputs, alignment check."""
    frames = {seq: [0, 1, 2] for seq in (0, 1, 2, 3, 4, 5, 7)}      # expert_train
    frames[6] = [0, 550, 1100]                                      # the three router_dev frames a sample of 3 picks
    synthetic.write_tree(tmp_path / "data", frames)
    common = ("--data-root", tmp_path / "data", "--work", tmp_path / "work", "--run", "tiny")
    train = (*common, "--epochs", 2, "--batch-size", 2, "--workers", 2, "--no-upload", "--skip-data-check")
    state_file = tmp_path / "work" / "tiny" / "state.json"

    first = run("train_spunet.py", *train, "--until-epoch", 1)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "starting from scratch" in first.stdout and "NOT the plan's recipe" in first.stdout
    assert json.loads(state_file.read_text())["epoch"] == 1
    again = run("train_spunet.py", *train, "--until-epoch", 1)     # repeating the command trains nothing more
    assert again.returncode == 0 and "nothing to do" in again.stdout
    assert json.loads(state_file.read_text())["epoch"] == 1

    second = run("train_spunet.py", *train)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "continuing from the local checkpoint" in second.stdout
    state = json.loads(state_file.read_text())
    assert state["epoch"] == 2 and [r["epoch"] for r in state["records"]] == [1, 2]
    assert all(r["iterations"] == 10 for r in state["records"])      # 21 scans, batch 2, the last one dropped
    log = (tmp_path / "work" / "tiny" / "train.log").read_text()
    assert "Resuming train at eval epoch: 1" in log and "Missing keys: []" in log

    assert "nothing to do" in run("train_spunet.py", *train).stdout
    other = run("train_spunet.py", *common, "--epochs", 3, "--batch-size", 2, "--workers", 2, "--no-upload",
                "--skip-data-check")
    assert other.returncode == 1 and "another recipe" in other.stdout

    dump = ("--data-root", tmp_path / "data", "--out", tmp_path / "dumps", "--work", tmp_path / "work",
            "--roles", "router_dev", "--frames-per-role", 3, "--workers", 2)
    done = run("dump_spunet.py", *dump, "--run", "tiny")
    assert done.returncode == 0, done.stdout + done.stderr
    for frame in frames[6]:
        logp = dumps.read_frame(tmp_path / "dumps", "spunet", 6, frame)
        points = (tmp_path / "data" / "dataset" / "sequences" / "06" / "velodyne" / f"{frame:06d}.bin").stat().st_size // 16
        assert logp.shape == (points, 19) and logp.dtype == np.float16
    assert "3 were already there" in run("dump_spunet.py", *dump, "--run", "tiny").stdout
    (tmp_path / "work" / "tiny" / "model" / "other.pth").write_bytes(b"not the same checkpoint")
    mixed = run("dump_spunet.py", *dump, "--checkpoint", tmp_path / "work" / "tiny" / "model" / "other.pth")
    assert mixed.returncode == 1 and "outputs of another checkpoint" in mixed.stdout

    check = ("--dumps", tmp_path / "dumps", "--data-root", tmp_path / "data", "--roles", "router_dev",
             "--frames-per-role", 3)
    passed = run("check_dumps.py", *check, "--min-accuracy", 0.1)   # 20 small steps already beat chance (5%)
    assert passed.returncode == 0 and "spunet: PASSED" in passed.stdout, passed.stdout + passed.stderr
