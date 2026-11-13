"""The voxel expert: SpUNet from Pointcept with this project's changes (docs/PLAN.md §5.1).

Pointcept itself is changed only by experts/pointcept.patch (imports, split names).
Every other difference from the upstream recipe is made here, in `build_config`,
on top of the unchanged upstream config file, so the list of differences is this
one function. Nothing here imports Pointcept at module level; call
experts.upstream.use("pointcept") first.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import time
import zlib
from pathlib import Path

from experts import upstream
from protocol import class_weights

UPSTREAM_CONFIG = "configs/semantic_kitti/semseg-spunet-v1m1-0-base.py"
ROLE = "expert_train"
EPOCHS = 50          # upstream
BATCH_SIZE = 12      # upstream (its total over all GPUs; here on one GPU, PLAN §5.1 item 7)
SEED = 0             # one expert seed (PLAN §5.3)
GRID_SIZE = 0.05     # upstream voxel size in metres

# PLAN §5.1 item 2. Upstream clamps every coordinate into this box, in training and in testing:
UPSTREAM_CLIP_BOX = (-35.2, -35.2, -4, 35.2, 35.2, 2)
# Ours clamps nothing. The packed data cannot hold a coordinate beyond 327 m
# (protocol.compact.MAX_ABS_M), and a rotation about z keeps a point within 327 * sqrt(2) m.
CLIP_BOX = (-1000.0, -1000.0, -1000.0, 1000.0, 1000.0, 1000.0)

EVALUATOR_HOOKS = ("SemSegEvaluator", "PreciseEvaluator")  # both read sequence 08 in upstream
KEPT_HOOKS = ["CheckpointLoader", "ModelHook", "IterationTimer", "InformationWriter", "CheckpointSaver"]
SESSION_HOOK = "ExpertSession"

# Filled by the launcher before training starts; read by the ExpertSession hook.
#   stop_after: stop this session after so many epochs (None = run to the end)
#   after_epoch: called with the epoch's record once its checkpoint is on disk
SESSION: dict = {}


def recipe(epochs: int = EPOCHS, batch_size: int = BATCH_SIZE, seed: int = SEED) -> dict:
    """Everything that decides what a training run computes.

    Two sessions may continue the same checkpoint only if their recipes are equal.
    """
    spec = upstream.UPSTREAM["pointcept"]
    return {
        "expert": "spunet", "upstream_commit": spec["commit"], "patch_sha256": upstream.patch_sha("pointcept"),
        "upstream_config": UPSTREAM_CONFIG, "role": ROLE, "epochs": epochs, "batch_size": batch_size, "seed": seed,
        "clip_box": list(CLIP_BOX), "class_weights": [round(w, 6) for w in class_weights.log_weights(ROLE)],
    }


def recipe_sha(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def _set_clip_box(transforms: list) -> None:
    clips = [t for t in transforms if t["type"] == "PointClip"]
    assert len(clips) == 1 and tuple(clips[0]["point_cloud_range"]) == UPSTREAM_CLIP_BOX, \
        f"the upstream transform list changed: {clips}"
    clips[0]["point_cloud_range"] = CLIP_BOX


def build_config(pointcept_dir: Path, data_root: Path, save_path: Path, *, epochs: int = EPOCHS,
                 batch_size: int = BATCH_SIZE, seed: int = SEED, num_worker: int = 16,
                 weight: Path | None = None, resume: bool = False):
    """The upstream SpUNet config with this project's changes. `data_root` holds dataset/sequences/SS/..."""
    from pointcept.utils.config import Config

    cfg = Config.fromfile(str(Path(pointcept_dir) / UPSTREAM_CONFIG))
    assert (cfg.batch_size, cfg.epoch, cfg.eval_epoch) == (BATCH_SIZE, EPOCHS, EPOCHS), "the upstream recipe changed"

    # item 1: the experts train on expert_train only
    cfg.data.train.split = ROLE
    cfg.data.train.data_root = str(data_root)
    cfg.data_root = str(data_root)

    # item 2: no point is clamped
    _set_clip_box(cfg.data.train.transform)

    # item 3: no validation and no test pass during training; the last checkpoint is the model
    cfg.evaluate = False
    cfg.data.pop("val")
    cfg.data.pop("test")
    cfg.pop("test")
    assert [h["type"] for h in cfg.hooks if h["type"] not in EVALUATOR_HOOKS] == KEPT_HOOKS, \
        f"the upstream hook list changed: {cfg.hooks}"
    cfg.hooks = [dict(h) for h in cfg.hooks if h["type"] not in EVALUATOR_HOOKS] + [dict(type=SESSION_HOOK)]
    cfg.hooks[0]["strict"] = True  # CheckpointLoader: a checkpoint that does not fit the model is an error
    cfg.enable_wandb = False

    # item 4: class weights -ln(f_c) refitted on expert_train
    criterion = cfg.model.criteria[0]
    assert criterion["type"] == "CrossEntropyLoss" and len(criterion["weight"]) == 19
    criterion["weight"] = class_weights.log_weights(ROLE)

    # item 7: the whole batch on one GPU, learning rate unchanged
    cfg.batch_size = batch_size
    cfg.epoch = cfg.eval_epoch = epochs
    cfg.num_worker = num_worker

    cfg.seed = seed
    cfg.save_path = str(save_path)
    cfg.weight = str(weight) if weight else None
    cfg.resume = resume
    cfg.data.train.loop = cfg.epoch // cfg.eval_epoch  # as upstream's default_config_parser does
    return cfg


def register_session_hook() -> None:
    """Add the ExpertSession hook to Pointcept's hook registry (once)."""
    import torch
    from pointcept.engines.hooks.builder import HOOKS
    from pointcept.engines.hooks.default import HookBase

    if HOOKS.get(SESSION_HOOK) is not None:
        return

    @HOOKS.register_module(SESSION_HOOK)
    class ExpertSession(HookBase):
        """Times every epoch, reports it to the launcher, and ends a session after a set number of epochs.

        It must be the last hook, so that the checkpoint of the epoch is on disk when it reports.
        The learning-rate schedule is built for the full number of epochs before this hook
        runs, so a shortened session is the first part of the full run, not a shorter run.
        """

        def before_train(self):
            stop_after = SESSION.get("stop_after")
            if stop_after:
                self.trainer.max_epoch = min(self.trainer.max_epoch, self.trainer.start_epoch + stop_after)
            SESSION["start_epoch"], SESSION["end_epoch"] = self.trainer.start_epoch, self.trainer.max_epoch

        def before_epoch(self):
            self._start = self._mark = time.time()
            self._iterations, self._waiting = 0, 0.0
            torch.cuda.reset_peak_memory_stats()

        def before_step(self):
            self._waiting += time.time() - self._mark  # time spent waiting for the data loader

        def after_step(self):
            self._iterations += 1
            self._mark = time.time()
            every = SESSION.get("print_every")
            if every and self._iterations % every == 0:
                loss = float(self.trainer.comm_info["model_output_dict"]["loss"].detach())
                print(f"  epoch {self.trainer.epoch + 1}/{SESSION.get('epochs', self.trainer.max_epoch)}, "
                      f"iteration {self._iterations}/{len(self.trainer.train_loader)}: "
                      f"{(self._mark - self._start) / self._iterations:.2f} s per iteration, loss {loss:.3f}",
                      flush=True)

        def after_epoch(self):
            record = {
                "epoch": self.trainer.epoch + 1, "seconds": round(time.time() - self._start, 1),
                "iterations": self._iterations, "data_wait_seconds": round(self._waiting, 1),
                "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            }
            callback = SESSION.get("after_epoch")
            if callback:
                callback(record)


# ---------------------------------------------------------------- per-point outputs (PLAN §5.1 item 5)

def dump_transform() -> list[dict]:
    """Upstream's validation transform without the label keys: one forward pass, no test-time augmentation.

    GridSample keeps one point of every 5 cm voxel as the voxel's input; `inverse` gives, for
    every point of the scan, the row of its voxel. The kept point is drawn at random, as in
    training; `frame_seed` makes the draw the same every time a frame is processed.
    """
    return [
        dict(type="PointClip", point_cloud_range=CLIP_BOX),
        dict(type="GridSample", grid_size=GRID_SIZE, hash_type="fnv", mode="train", return_grid_coord=True,
             return_inverse=True),
        dict(type="ToTensor"),
        dict(type="Collect", keys=("coord", "grid_coord", "inverse"), feat_keys=("coord", "strength")),
    ]


def frame_seed(sequence: int, frame: int) -> int:
    return zlib.crc32(f"{sequence:02d}/{frame:06d}".encode())


def voxelize(points, transform, seed: int) -> dict:
    """Turn a scan, float32 (N, 4) = x, y, z, remission, into the model's input plus `inverse` (N,)."""
    import numpy as np

    np.random.seed(seed)
    scan = np.ascontiguousarray(points, dtype=np.float32)
    return transform(dict(coord=scan[:, :3].copy(), strength=scan[:, 3:4].copy()))


def point_log_probabilities(model, sample: dict, device: str = "cuda"):
    """float32 array (N, 19): the model's log class distribution for every point of the scan, in scan order.

    Full precision, as in upstream's own evaluation code (training uses mixed precision;
    spconv 2.3.8 has no half-precision path for a model in evaluation mode).
    """
    import torch

    inverse = sample["inverse"]
    inputs = {key: value.to(device, non_blocking=True) for key, value in sample.items() if key != "inverse"}
    with torch.no_grad():
        logits = model(inputs)["seg_logits"]
    logp = torch.log_softmax(logits.float(), dim=1)  # one row per voxel
    return logp[inverse.to(device)].cpu().numpy()    # one row per point: every point takes its voxel's row
