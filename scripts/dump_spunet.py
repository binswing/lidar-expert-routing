"""Write the voxel expert's per-point outputs (docs/PLAN.md §5.1 item 5, §5.3).

    python scripts/dump_spunet.py --run spunet-v1 --roles router_train router_dev
    python scripts/dump_spunet.py --run spunet-v1 --roles router_dev --frames-per-role 10   # a sample

For every frame: one forward pass (no test-time augmentation), then the log of the
model's class distribution for every point of the scan, float16, shape (N, 19), in
the point order of the .bin file (format: protocol/dumps.py). Every point takes the
output of its 5 cm voxel.

Only router-side frames are accepted. Frames whose output file exists are skipped,
so the script is safe to repeat. An output folder belongs to one checkpoint: the
script refuses to add outputs of another checkpoint to it. Needs the data on disk
and a GPU.

With --reuse-stored the script first asks the outputs repo: if this checkpoint's
outputs for the roles are stored there (scripts/pack_dumps.py), they are restored
and nothing is computed, so a later session works with exactly the stored values.
Writes results/dumps/spunet_<run>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experts import spunet, upstream  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from protocol.dumps import sample_frames, scan_path  # noqa: E402
from scripts import hf_store, restore_dumps  # noqa: E402
from scripts._common import load_dotenv, results_dir, run_masked, write_json  # noqa: E402
from scripts.train_spunet import CHECKPOINT, STATE  # noqa: E402

EXPERT = "spunet"


class Scans:
    """The scans to process, voxelised in data loader workers."""

    def __init__(self, data_root: Path, frames: list[str]):
        self.data_root, self.frames = data_root, frames
        self.transform = None

    def __len__(self) -> int:
        return len(self.frames)

    def __getitem__(self, index: int) -> dict:
        from pointcept.datasets.transform import Compose

        if self.transform is None:
            self.transform = Compose(spunet.dump_transform())
        sequence, frame = splits.parse_frame_id(self.frames[index])
        points = np.fromfile(scan_path(self.data_root, sequence, frame), dtype="<f4").reshape(-1, 4)
        sample = spunet.voxelize(points, self.transform, spunet.frame_seed(sequence, frame))
        return {"sequence": sequence, "frame": frame, "points": len(points), "sample": sample}


def load_model(folder: Path, checkpoint: Path | None):
    """SpUNet with the weights of a checkpoint; with `None`, untrained weights (for tests of the pipeline only)."""
    import torch
    from pointcept.models import build_model
    from pointcept.utils.config import Config

    cfg = Config.fromfile(str(folder / spunet.UPSTREAM_CONFIG))
    model = build_model(cfg.model).cuda().eval()
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cuda", weights_only=False)
        weights = {key.removeprefix("module."): value for key, value in saved["state_dict"].items()}
        model.load_state_dict(weights, strict=True)
    return model


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--out", type=Path, default=Path("/tmp/dumps"), help="outputs go to <out>/spunet/sequences/...")
    parser.add_argument("--roles", nargs="+", default=["router_train", "router_dev"], choices=splits.ROUTER_SIDE_ROLES)
    parser.add_argument("--frames-per-role", type=int, metavar="N", help="only N frames per role, spread evenly")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="use the last checkpoint of this training run (local --work folder, else the repo)")
    source.add_argument("--checkpoint", type=Path, help="use this checkpoint file")
    source.add_argument("--untrained", action="store_true",
                        help="random weights: tests the pipeline only; the outputs mean nothing")
    parser.add_argument("--work", type=Path, default=Path("/tmp/work"), help="where training runs live locally")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-stored", action="store_true",
                        help="if the outputs repo already holds this checkpoint's outputs for these roles, "
                             "restore those instead of computing them again")
    args = parser.parse_args()
    if args.untrained:
        args.out = args.out / "_untrained"  # never next to the outputs of a trained model

    frames = [frame for role in args.roles for frame in sample_frames(role, args.frames_per_role)]
    splits.check_not_expert(frames)  # raises ProtocolError; no expert_train frame reaches the router side
    missing = [f for f in frames if not scan_path(args.data_root, *splits.parse_frame_id(f)).exists()]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} scans are not on disk, e.g. {missing[0]}. "
              f"Run scripts/restore_data.py --roles {' '.join(args.roles)} first.")
        return 1

    folder = upstream.use("pointcept")
    checkpoint, state = args.checkpoint, None
    if args.run:
        checkpoint = args.work / args.run / CHECKPOINT
        if not checkpoint.exists():
            hf_store.check("checkpoints", write=False)
            checkpoint = hf_store.download("checkpoints", f"{args.run}/{CHECKPOINT}", args.work)
            hf_store.download("checkpoints", f"{args.run}/{STATE}", args.work)
        state_path = args.work / args.run / STATE
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    source_note = ("UNTRAINED weights (pipeline test only)" if args.untrained else
                   f"checkpoint {checkpoint}" + (f", epoch {state['epoch']} of {state['recipe']['epochs']}" if state else ""))
    print(f"SpUNet outputs for {len(frames)} frames of {args.roles}; {source_note}", flush=True)

    # one output folder holds the outputs of one checkpoint only
    fingerprint = {"untrained": bool(args.untrained),
                   "checkpoint_sha256": None if args.untrained else compact.sha256_of(checkpoint),
                   "epoch": state["epoch"] if state else None,
                   "recipe_sha256": state["recipe_sha256"] if state else None}
    if args.reuse_stored and not args.untrained and args.frames_per_role is None and restore_dumps.stored(
            EXPERT, fingerprint["checkpoint_sha256"], args.roles):
        # a repeated computation can differ in the last bits; every session must work with the stored values
        print("the outputs repo already holds these outputs: restoring them instead of computing them again", flush=True)
        return restore_dumps.main(["--experts", EXPERT, "--roles", *args.roles, "--out", str(args.out)])
    refusal = dumps.claim(args.out, EXPERT, fingerprint)
    if refusal:
        print("STOP: " + refusal)
        return 1

    import torch

    model = load_model(folder, None if args.untrained else checkpoint)
    todo = [f for f in frames if not dumps.frame_path(args.out, EXPERT, *splits.parse_frame_id(f)).exists()]
    loader = torch.utils.data.DataLoader(Scans(args.data_root, todo), batch_size=None, shuffle=False,
                                         num_workers=min(args.workers, max(1, len(todo))) if todo else 0)
    started = time.time()
    points = 0
    for done, item in enumerate(loader, start=1):
        logp = spunet.point_log_probabilities(model, item["sample"])
        if len(logp) != item["points"]:
            raise dumps.DumpError(f"{item['sequence']:02d}/{item['frame']:06d}: {len(logp)} rows for {item['points']} points")
        dumps.write_frame(args.out, EXPERT, item["sequence"], item["frame"], logp)
        points += len(logp)
        if done % 200 == 0 or done == len(todo):
            print(f"  {done}/{len(todo)} frames, {(time.time() - started) / done:.3f} s per frame", flush=True)
    seconds = time.time() - started

    report = {
        "expert": EXPERT, "roles": args.roles, "frames": len(frames), "frames_written_now": len(todo),
        "frames_already_there": len(frames) - len(todo), "points_written_now": points,
        "seconds": round(seconds, 1), "seconds_per_frame": round(seconds / len(todo), 4) if todo else None,
        "checkpoint": None if args.untrained else str(checkpoint), **fingerprint,
        "out": str(args.out), "test_time_augmentation": False, "precision": "float32",
    }
    name = "untrained" if args.untrained else (args.run or checkpoint.stem)
    write_json(results_dir("dumps") / f"spunet_{name}.json", report)
    print(f"written {len(todo)} frames ({points:,} points) in {seconds:.0f} s"
          + (f", {seconds / len(todo):.3f} s per frame" if todo else "")
          + f"; {len(frames) - len(todo)} were already there; outputs under {args.out / EXPERT}")
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
