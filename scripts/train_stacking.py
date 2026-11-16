"""Train a stacking baseline on router_train and score it on router_dev (docs/PLAN.md §8, baselines 6 and 6b).

    python scripts/train_stacking.py --method stacking             # baseline 6
    python scripts/train_stacking.py --method stacking_residual    # baseline 6b

The model (router/models.py) reads, per point, both experts' log-probabilities at
their temperatures and the 13 router inputs, all standardised with the statistics of
router_train. It is trained with L_seg (router/losses.py) and the plan's defaults:
AdamW, learning rate 0.001, weight decay 0.0001, a cosine schedule, 20 passes over
router_train, 4 whole scans per step, the model of the last step kept. router_dev is
only scored, after training; nothing is selected on it here.

After 30 steps the script projects the time for the whole schedule and stops if it
is above --max-minutes, so a run never takes much longer than expected.

Safe to repeat: a run that is already in the checkpoint repo with the same recipe is
reported, not trained again. Writes results/router/runs/<run>/ (model.pt,
report.json, dev_frame_confusions.npy) and uploads the three files to the private
checkpoint repo under router/runs/<run>/. With --frames-per-role both splits are
sampled: a test of the pipeline, never uploaded.

Needs the scans, labels and both experts' outputs for router_train and router_dev
on disk; the temperatures and the input statistics are fetched from the checkpoint
repo if they are not there. Uses the GPU if there is one.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import class_weights, dumps, splits  # noqa: E402
from router import data, features, files, models, training  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

TRAIN_ROLE, DEV_ROLE = "router_train", "router_dev"
RUNS = "router/runs"   # folder in the checkpoint repo and under results/


def fitted_file(given: Path | None, name_in_repo: str) -> Path:
    """The local copy of a fitted file; fetched from the checkpoint repo if it is neither given nor on the disk."""
    root = results_dir("router").parent
    path = given or root / name_in_repo
    if not path.exists() and given is None:
        hf_store.check("checkpoints", write=False)
        hf_store.download("checkpoints", name_in_repo, root)
        print(f"fetched from the checkpoint repo: {name_in_repo}", flush=True)
    return path


def percent(value: float | None, width: int = 6) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{100 * value:{width}.1f}"


def print_scores(result: dict, cfg: dict) -> None:
    print(f"mIoU over the 19 classes:               {percent(result['miou'])}%")
    print(f"mIoU over the 17 router-side classes:   {percent(result['miou_seen_classes'])}%  "
          f"(without {', '.join(cfg['seen_class_miou_excludes'])})")
    print(f"point accuracy:                         {percent(result['accuracy'])}%")
    print("IoU per class (%; n/a = no labelled point of the class in this split):")
    names = cfg["class_names"]
    for row in range(0, len(names), 5):
        print("  " + " | ".join(f"{n} {percent(result['iou'][n], 5)}" for n in names[row:row + 5]))
    print("mIoU per range bin (3D distance):")
    for b in result["range_bins"]:
        high = "+" if b["to_m"] is None else f"-{b['to_m']:g}"
        print(f"  {b['from_m']:g}{high} m: {percent(b['miou'], 5)}%  ({b['points']:,} points)")
    print(f"  far subset, {result['far']['from_m']:g} m and more: {percent(result['far']['miou'], 5)}%  "
          f"({result['far']['points']:,} points)")
    print(f"calibration: ECE {100 * result['ece']:.2f}% | NLL {result['nll']:.4f} | Brier {result['brier']:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=models.METHODS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", help="name of the run (default: <method>-seed<seed>)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--frames-per-step", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-minutes", type=float, default=45.0,
                        help="stop after the timing steps if the projected training time is above this")
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--temperatures", type=Path, metavar="FILE", help="default: results/router/temperatures.json")
    parser.add_argument("--feature-stats", type=Path, metavar="FILE", help="default: results/router/feature_stats.json")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="train and score on N frames per split (a test of the pipeline; never uploaded)")
    parser.add_argument("--no-upload", action="store_true", help="keep the run on the local disk only")
    parser.add_argument("--force", action="store_true", help="train again even if the run is in the checkpoint repo")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()
    run = args.run or f"{args.method}-seed{args.seed}"

    train_frames = dumps.sample_frames(TRAIN_ROLE, args.frames_per_role)
    dev_frames = dumps.sample_frames(DEV_ROLE, args.frames_per_role)
    splits.check_not_expert(train_frames + dev_frames)
    sample = len(train_frames) < len(splits.frames(TRAIN_ROLE)) or len(dev_frames) < len(splits.frames(DEV_ROLE))
    upload = not (args.no_upload or sample)
    needed = [(expert, extra) for expert in dumps.EXPERTS for extra in (None, *dumps.EXTRAS[expert])]
    for role, frames in ((TRAIN_ROLE, train_frames), (DEV_ROLE, dev_frames)):
        missing = [f for f in frames if not all(
            dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f), extra=extra).exists() for expert, extra in needed)]
        if missing:
            print(f"STOP: {len(missing)} of {len(frames)} frames of {role} lack an expert output under {args.dumps}, "
                  f"e.g. {missing[0]}. Get them first (scripts/restore_dumps.py --experts {' '.join(dumps.EXPERTS)}).")
            return 1
    sources = files.expert_sources(args.dumps)

    temperature_file = fitted_file(args.temperatures, files.TEMPERATURES)
    temperatures, refusal = files.read_temperatures(temperature_file, sources)
    stats_file, stats = fitted_file(args.feature_stats, files.FEATURE_STATS), None
    if refusal is None:
        stats, refusal = files.read_feature_stats(stats_file, sources, temperatures, features.NAMES)
    if refusal is None and not sample:
        for path in (temperature_file, stats_file):
            if json.loads(path.read_text(encoding="utf-8")).get("sample_only"):
                refusal = f"{path} was fitted on a sample of router_train; a real run needs the real file"
    if refusal:
        print("STOP: " + refusal)
        return 1

    recipe = {
        "method": args.method, "seed": args.seed, "epochs": args.epochs, "frames_per_step": args.frames_per_step,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay, "optimizer": "AdamW",
        "schedule": "cosine from the learning rate to 0 over all steps, no warm-up",
        "model": "MLP 51 -> 128 -> 128 -> 19, ReLU" + ("; added to the mean of ln q_k; last layer starts at zero"
                                                          if args.method == "stacking_residual" else ""),
        "loss": "per scan: cross-entropy weighted by -ln f_c of router_train, plus Lovasz-Softmax; labelled points only",
        "kept": "the model of the last step", "train_role": TRAIN_ROLE, "train_frames": len(train_frames),
        "temperatures": temperatures, "expert_checkpoints": {e: sources[e].get("checkpoint_sha256") for e in dumps.EXPERTS},
        "feature_stats_sha256": hashlib.sha256(stats_file.read_bytes()).hexdigest(),
    }
    recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    folder = results_dir("router") / "runs" / run
    in_repo = {name: f"{RUNS}/{run}/{name}" for name in ("model.pt", "report.json", "dev_frame_confusions.npy")}
    cfg = metrics.load_config()
    print(f"run {run}: {args.method}, seed {args.seed}, {args.epochs} epochs of {len(train_frames)} frames, "
          f"{args.frames_per_step} frames per step, recipe {recipe_sha[:12]}"
          + (" (A SAMPLE of both splits: a test, not a result)" if sample else ""), flush=True)
    if upload:
        found = hf_store.check("checkpoints", write=True)
        print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)
        if in_repo["report.json"] in set(hf_store.listing("checkpoints")) and not args.force:
            stored = json.loads(hf_store.download("checkpoints", in_repo["report.json"], folder / "_repo")
                                .read_text(encoding="utf-8"))
            if stored["recipe_sha256"] != recipe_sha:
                changed = sorted(key for key in recipe if stored["recipe"].get(key) != recipe[key])
                print(f"STOP: the checkpoint repo holds a run {run} with another recipe (different: {changed}). "
                      "Give this run another name with --run.")
                return 1
            print(f"\n=== {run} is already in the checkpoint repo (trained {stored.get('finished_utc')}); "
                  f"nothing was trained. Its scores on {DEV_ROLE}: ===")
            print_scores(stored["dev"], cfg)
            return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale = [temperatures[expert] for expert in dumps.EXPERTS]
    standardiser = training.Standardiser.from_stats(stats, device)
    weights = torch.tensor(class_weights.log_weights(TRAIN_ROLE), dtype=torch.float32, device=device)

    def load(name: str) -> data.Frame:
        return data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name))

    def to_points(frame: data.Frame) -> training.Points:
        return training.points_of(frame, scale, standardiser, device)

    torch.manual_seed(args.seed)
    model = models.build(args.method).to(device)
    parameters = models.parameter_count(model)
    print(f"model: {parameters:,} parameters, on {device}", flush=True)
    started = time.time()
    try:
        history = training.train(model, train_frames, load, to_points, weights, epochs=args.epochs,
                                 frames_per_step=args.frames_per_step, learning_rate=args.learning_rate,
                                 weight_decay=args.weight_decay, seed=args.seed, workers=args.workers,
                                 max_minutes=args.max_minutes)
    except training.TooLong as error:
        print(f"STOP: {error}. Nothing was saved. Agree on the run in the chat first, then raise --max-minutes.")
        return 1
    train_seconds = time.time() - started

    evaluator = metrics.Evaluator(per_frame=True)
    started = time.time()
    for done, frame in enumerate(data.read_ahead(dev_frames, load, workers=args.workers), start=1):
        points = to_points(frame)
        keep = frame.target != metrics.IGNORE
        prob = training.predict(model, training.labelled(points)).numpy()
        evaluator.add(frame.target[keep], frame.xyz[keep], prob=prob, group=frame.sequence)
        if done % 200 == 0 or done == len(dev_frames):
            print(f"  scoring {DEV_ROLE}: {done}/{len(dev_frames)} frames, {(time.time() - started) / done:.3f} s per frame",
                  flush=True)
    result = evaluator.summary()

    report = {"run": run, "method": args.method, "seed": args.seed, "sample_only": sample, "recipe": recipe,
              "recipe_sha256": recipe_sha, "parameters": parameters, "history": history,
              "train_seconds": round(train_seconds, 1), "eval_seconds": round(time.time() - started, 1),
              "device": device, "dev_role": DEV_ROLE, "dev_frames": len(dev_frames), "dev": result, "sources": sources,
              "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "method": args.method, "recipe": recipe, "recipe_sha256": recipe_sha},
               folder / "model.pt")
    write_json(folder / "report.json", report)
    np.save(folder / "dev_frame_confusions.npy", np.stack(evaluator.per_frame))   # for the block bootstrap (PLAN §9)

    print(f"\n=== {run} on {DEV_ROLE}: {len(dev_frames)} frames, {result['points']:,} scored points"
          + (" (A SAMPLE of both splits: a test, not a result)" if sample else "") + " ===")
    print(f"{args.method}, seed {args.seed}: {parameters:,} parameters, trained {train_seconds / 60:.1f} min on "
          f"{len(train_frames)} frames of {TRAIN_ROLE}; loss of the first and the last epoch: "
          f"{history[0]['loss']:.4f} and {history[-1]['loss']:.4f}")
    print_scores(result, cfg)
    print(f"written: {folder}")
    if upload:
        hf_store.upload("checkpoints", {in_repo[name]: folder / name for name in in_repo})
        print(f"uploaded to the checkpoint repo under {RUNS}/{run}/")
    else:
        print("not uploaded" + (" (a run on samples is never uploaded)" if sample else ""))
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
