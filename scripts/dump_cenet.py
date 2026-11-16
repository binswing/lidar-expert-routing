"""Write the range-image expert's per-point outputs (docs/PLAN.md §5.2 items 4-6, §5.3).

    python scripts/dump_cenet.py --run cenet-v1 --roles router_train router_dev
    python scripts/dump_cenet.py --run cenet-v1 --roles router_dev --frames-per-role 10   # a sample

For every frame: one forward pass on the range image (no test-time augmentation),
then a class distribution for every point from the pixels around it (the soft KNN
of experts/cenet.py). Written per frame: the log of that distribution, float16,
shape (N, 19), in the point order of the .bin file, and `lost_pixel`, one flag per
point that is set when a closer point occupies the point's pixel (format:
protocol/dumps.py).

The image width is that of the stage the checkpoint was trained in (2048 for the
finished model). Only router-side frames are accepted; frames whose output exists
are skipped; an output folder belongs to one checkpoint. Needs the data on disk
and a GPU. Writes results/dumps/cenet_<run>.json.

With --reuse-stored the script first asks the outputs repo: if this checkpoint's
outputs for the roles are stored there (scripts/pack_dumps.py), they are restored
and nothing is computed, so a later session works with exactly the stored values.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experts import cenet, upstream  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from protocol.dumps import sample_frames, scan_path  # noqa: E402
from scripts import hf_store, restore_dumps  # noqa: E402
from scripts._common import load_dotenv, results_dir, run_masked, write_json  # noqa: E402
from scripts.train_cenet import CHECKPOINT, STATE, stage_folder  # noqa: E402

EXPERT = "cenet"


def latest_stage(state: dict) -> int:
    """Number (1..3) of the stage that holds the run's newest checkpoint."""
    epochs = tuple(state["recipe"]["stage_epochs"])
    if state["epoch"] >= sum(epochs):
        return len(epochs)
    index, done_in_stage = cenet.locate(state["epoch"], epochs)
    number = index + 1 if done_in_stage > 0 else index
    if number < 1:
        raise dumps.DumpError("the run has no checkpoint yet")
    return number


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--out", type=Path, default=Path("/tmp/dumps"), help="outputs go to <out>/cenet/sequences/...")
    parser.add_argument("--roles", nargs="+", default=["router_train", "router_dev"], choices=splits.ROUTER_SIDE_ROLES)
    parser.add_argument("--frames-per-role", type=int, metavar="N", help="only N frames per role, spread evenly")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", help="use the newest checkpoint of this training run (local --work folder, else the repo)")
    source.add_argument("--untrained", action="store_true",
                        help="random weights at 64 x 2048: tests the pipeline only; the outputs mean nothing")
    parser.add_argument("--work", type=Path, default=Path("/tmp/work"), help="where training runs live locally")
    parser.add_argument("--workers", type=int, default=6)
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

    folder = upstream.use("cenet")
    checkpoint, state, number = None, None, len(cenet.STAGES)
    if args.run:
        state_path = args.work / args.run / STATE
        if not state_path.exists():
            hf_store.check("checkpoints", write=False)
            state_path = hf_store.download("checkpoints", f"{args.run}/{STATE}", args.work)
        state = json.loads(state_path.read_text(encoding="utf-8"))
        number = latest_stage(state)
        checkpoint = args.work / args.run / stage_folder(number) / CHECKPOINT
        if not checkpoint.exists():
            hf_store.check("checkpoints", write=False)
            checkpoint = hf_store.download("checkpoints", f"{args.run}/{stage_folder(number)}/{CHECKPOINT}", args.work)
    stage = cenet.STAGES[number - 1]
    if args.reuse_stored and not args.untrained and args.frames_per_role is None and restore_dumps.stored(
            EXPERT, compact.sha256_of(checkpoint), args.roles):
        # a repeated computation can differ in the last bits; every session must work with the stored values
        print("the outputs repo already holds these outputs: restoring them instead of computing them again", flush=True)
        return restore_dumps.main(["--experts", EXPERT, "--roles", *args.roles, "--out", str(args.out)])
    arch, data = cenet.build_arch_config(folder, stage), cenet.build_data_config(folder)
    source_note = ("UNTRAINED weights (pipeline test only)" if args.untrained else
                   f"checkpoint {checkpoint}, epoch {state['epoch']} of {sum(state['recipe']['stage_epochs'])}")
    print(f"CENet outputs for {len(frames)} frames of {args.roles} at 64 x {stage.width}; {source_note}", flush=True)

    fingerprint = {"untrained": bool(args.untrained),
                   "checkpoint_sha256": None if args.untrained else compact.sha256_of(checkpoint),
                   "epoch": state["epoch"] if state else None, "stage": number, "width": stage.width,
                   "recipe_sha256": state["recipe_sha256"] if state else None}
    refusal = dumps.claim(args.out, EXPERT, fingerprint)
    if refusal:
        print("STOP: " + refusal)
        return 1

    import torch
    from dataset.kitti.parser import SemanticKitti

    model = cenet.build_model(arch)
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["state_dict"], strict=True)
    model = model.cuda().eval()

    todo = [f for f in frames if not dumps.frame_path(args.out, EXPERT, *splits.parse_frame_id(f)).exists()]
    sequences = sorted({splits.parse_frame_id(f)[0] for f in todo})
    points = lost_points = 0
    started = time.time()
    if todo:
        dataset = SemanticKitti(root=str(args.data_root / "dataset"), sequences=sequences, labels=data["labels"],
                                color_map=data["color_map"], learning_map=data["learning_map"],
                                learning_map_inv=data["learning_map_inv"], sensor=arch["dataset"]["sensor"],
                                max_points=arch["dataset"]["max_points"], gt=False)
        index_of = {}
        for index, path in enumerate(dataset.scan_files):
            path = Path(path)
            index_of[splits.frame_id(int(path.parts[-3]), int(path.stem))] = index
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, [index_of[f] for f in todo]),
                                             batch_size=None, shuffle=False, num_workers=args.workers)
        knn_params = arch["post"]["KNN"]["params"]
        for done, (frame_name, item) in enumerate(zip(todo, loader), start=1):
            sequence, frame = splits.parse_frame_id(frame_name)
            if (int(item[4]), item[5]) != (sequence, f"{frame:06d}.label"):   # upstream's sequence and file name
                raise dumps.DumpError(f"expected {frame_name}, the data set gave {item[4]}/{item[5]}")
            logp, lost = cenet.point_outputs(model, item, knn_params)
            on_disk = scan_path(args.data_root, sequence, frame).stat().st_size // 16
            if len(logp) != on_disk:
                raise dumps.DumpError(f"{frame_name}: {len(logp)} rows for {on_disk} points")
            dumps.write_frame(args.out, EXPERT, sequence, frame, logp, extras={"lost_pixel": lost})
            points += len(logp)
            lost_points += int(lost.sum())
            if done % 200 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)} frames, {(time.time() - started) / done:.3f} s per frame", flush=True)
    seconds = time.time() - started

    report = {
        "expert": EXPERT, "roles": args.roles, "frames": len(frames), "frames_written_now": len(todo),
        "frames_already_there": len(frames) - len(todo), "points_written_now": points,
        "lost_pixel_share_now": round(lost_points / points, 4) if points else None,
        "seconds": round(seconds, 1), "seconds_per_frame": round(seconds / len(todo), 4) if todo else None,
        "checkpoint": None if args.untrained else str(checkpoint), **fingerprint,
        "out": str(args.out), "test_time_augmentation": False, "precision": "float32",
        "knn": arch["post"]["KNN"]["params"],
    }
    write_json(results_dir("dumps") / f"cenet_{'untrained' if args.untrained else args.run}.json", report)
    print(f"written {len(todo)} frames ({points:,} points) in {seconds:.0f} s"
          + (f", {seconds / len(todo):.3f} s per frame; {100 * lost_points / points:.1f}% of the points share "
             f"their pixel with a closer point" if todo else "")
          + f"; {len(frames) - len(todo)} were already there; outputs under {args.out / EXPERT}")
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
