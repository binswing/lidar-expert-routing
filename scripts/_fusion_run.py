"""What the training scripts of the learned fusion methods share (docs/PLAN.md §7, §8).

scripts/train_stacking.py and scripts/train_router.py differ in the model and in the
loss. Everything else is here: the common arguments, the fitted files, the check
against the checkpoint repo, the training run, the scoring of router_dev, and the
stored run.

A run trains on router_train with the plan's defaults (AdamW, learning rate 0.001,
weight decay 0.0001, a cosine schedule, 20 passes, 4 whole scans per step, the model
of the last step kept) and is scored on router_dev once, after training; nothing is
selected on router_dev here. After 30 steps the time for the whole schedule is
projected, and the run stops if that is above --max-minutes.

A finished run is written to results/router/runs/<run>/ (model.pt, report.json,
dev_frame_confusions.npy) and uploaded to the private checkpoint repo under
router/runs/<run>/. A run that is already there with the same recipe is reported,
not trained again; the same name with another recipe is refused. With
--frames-per-role both splits are sampled: a test of the pipeline, never uploaded.

With --neighbourhood (the RQ2 ablation "per-point vs neighbourhood", PLAN §7, §10) the
model also reads the 76 neighbourhood inputs of every point (router/features.py
`context`), standardised with router/feature_stats_neighbourhood.json
(scripts/fit_neighbourhood_stats.py). The 15 nearest neighbours of every point of the
training scans are found once, before training, with many threads, and kept in memory
as int32 (about 21 GB for router_train); those of the dev scans are found while they
are read. The recipe of a run without --neighbourhood is exactly what it was before.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from eval import metrics
from protocol import class_weights, dumps, splits
from router import data, features, files, models, neighbours, runs, training
from scripts import hf_store
from scripts._common import results_dir, write_json

TRAIN_ROLE, DEV_ROLE = "router_train", "router_dev"
RUNS = runs.FOLDER   # folder in the checkpoint repo and under results/
RUN_FILES = ("model.pt", runs.REPORT, "dev_frame_confusions.npy")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments every learned fusion method takes."""
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run", help="name of the run (default: built from the method, its settings and the seed)")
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
    parser.add_argument("--neighbourhood", action="store_true",
                        help="add the 76 neighbourhood inputs (the RQ2 ablation per-point vs neighbourhood)")
    parser.add_argument("--neighbourhood-stats", type=Path, metavar="FILE",
                        help="default: results/router/feature_stats_neighbourhood.json, fetched from the checkpoint repo")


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


@dataclass
class Setup:
    """What a run needs before any model exists: the frames and the fitted files, checked."""
    train_frames: list[str]
    dev_frames: list[str]
    sample: bool          # fewer frames than the splits hold: a test, never uploaded
    upload: bool
    sources: dict         # per expert: what its stored outputs were computed from
    temperatures: dict    # per expert: T_k
    stats: dict           # the statistics of the inputs on router_train
    stats_file: Path
    context_stats: dict | None = None   # the neighbourhood ablation: the statistics of its 76 inputs on router_train
    context_file: Path | None = None


def prepare(args: argparse.Namespace, unit_temperatures: bool = False) -> Setup | None:
    """Check the frames, the experts' outputs and the fitted files. Prints the reason and returns None on a refusal.

    With `unit_temperatures` both experts are taken at T = 1 (the RQ2 ablation "T_k = 1", PLAN §10): the fitted
    temperatures are not read, and the input statistics must be the ones computed at T = 1
    (scripts/fit_feature_stats.py --unit-temperatures).
    """
    train_frames = dumps.sample_frames(TRAIN_ROLE, args.frames_per_role)
    dev_frames = dumps.sample_frames(DEV_ROLE, args.frames_per_role)
    splits.check_not_expert(train_frames + dev_frames)
    sample = len(train_frames) < len(splits.frames(TRAIN_ROLE)) or len(dev_frames) < len(splits.frames(DEV_ROLE))
    needed = [(expert, extra) for expert in dumps.EXPERTS for extra in (None, *dumps.EXTRAS[expert])]
    for role, frames in ((TRAIN_ROLE, train_frames), (DEV_ROLE, dev_frames)):
        missing = [f for f in frames if not all(
            dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f), extra=extra).exists() for expert, extra in needed)]
        if missing:
            print(f"STOP: {len(missing)} of {len(frames)} frames of {role} lack an expert output under {args.dumps}, "
                  f"e.g. {missing[0]}. Get them first (scripts/restore_dumps.py --experts {' '.join(dumps.EXPERTS)}).")
            return None
    sources = files.expert_sources(args.dumps)

    if unit_temperatures:
        temperature_file, temperatures, refusal = None, {expert: 1.0 for expert in dumps.EXPERTS}, None
    else:
        temperature_file = fitted_file(args.temperatures, files.TEMPERATURES)
        temperatures, refusal = files.read_temperatures(temperature_file, sources)
    stats_file = fitted_file(args.feature_stats, files.FEATURE_STATS_UNIT if unit_temperatures else files.FEATURE_STATS)
    stats = None
    if refusal is None:
        stats, refusal = files.read_feature_stats(stats_file, sources, temperatures, features.NAMES)
    context_file = context_stats = None
    if refusal is None and getattr(args, "neighbourhood", False):
        context_file = fitted_file(args.neighbourhood_stats, files.FEATURE_STATS_CONTEXT)
        context_stats, refusal = files.read_context_stats(context_file, sources, temperatures, features.CONTEXT_NAMES,
                                                          neighbours.K)
    if refusal is None and not sample:
        for path in (path for path in (temperature_file, stats_file, context_file) if path is not None):
            if json.loads(path.read_text(encoding="utf-8")).get("sample_only"):
                refusal = f"{path} was fitted on a sample of router_train; a real run needs the real file"
    if refusal:
        print("STOP: " + refusal)
        return None
    return Setup(train_frames, dev_frames, sample, not (args.no_upload or sample), sources, temperatures, stats, stats_file,
                 context_stats, context_file)


def base_recipe(args: argparse.Namespace, setup: Setup, method: str, model: str, loss: str) -> dict:
    """What decides the result of a run, for every method. A method adds its own settings to this."""
    return {
        "method": method, "seed": args.seed, "epochs": args.epochs, "frames_per_step": args.frames_per_step,
        "learning_rate": args.learning_rate, "weight_decay": args.weight_decay, "optimizer": "AdamW",
        "schedule": "cosine from the learning rate to 0 over all steps, no warm-up",
        "model": model, "loss": loss,
        "kept": "the model of the last step", "train_role": TRAIN_ROLE, "train_frames": len(setup.train_frames),
        "temperatures": setup.temperatures,
        "expert_checkpoints": {e: setup.sources[e].get("checkpoint_sha256") for e in dumps.EXPERTS},
        "feature_stats_sha256": hashlib.sha256(setup.stats_file.read_bytes()).hexdigest(),
    } | ({} if setup.context_stats is None else {"neighbourhood": {   # only in the ablation: other recipes stay as they were
        "inputs": list(features.CONTEXT_NAMES), "neighbours": neighbours.K,
        "what": "per expert, the mean and the largest q_k(c) at T_k over the point's 15 nearest other points of the "
                "scan, labelled or not; standardised with the statistics of router_train",
        "stats_sha256": hashlib.sha256(setup.context_file.read_bytes()).hexdigest()}})


def execute(args: argparse.Namespace, setup: Setup, *, run: str, method: str, title: str, recipe: dict,
            make_objective, make_observer=None, show_extra=None, with_neighbours: bool = False,
            model_options: dict | None = None) -> int:
    """Train and score one run, or report it from the checkpoint repo if it is already there.

    `title` names the method and its settings in the printed lines. `make_objective(class_weights)` returns
    the loss of one scan (router/training.py). `make_observer()`, if given, returns an object whose
    `add(model, points, pred)` sees every scored dev scan and whose `report()` is added to the run's report;
    `show_extra(report)` prints that part. With `with_neighbours` every scan also gets its disputed points and
    their nearest neighbours (router/neighbours.py), found in the reading threads; baseline 7 needs them.
    `model_options` go to models.build (the router's `columns`, for an ablation of PLAN §10).
    """
    train_frames, dev_frames, sample = setup.train_frames, setup.dev_frames, setup.sample
    recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    folder = results_dir("router") / "runs" / run
    in_repo = {name: f"{RUNS}/{run}/{name}" for name in RUN_FILES}
    cfg = metrics.load_config()
    print(f"run {run}: {title}, seed {args.seed}, {args.epochs} epochs of {len(train_frames)} frames, "
          f"{args.frames_per_step} frames per step, recipe {recipe_sha[:12]}"
          + (" (A SAMPLE of both splits: a test, not a result)" if sample else ""), flush=True)
    if setup.upload:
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
            if show_extra is not None:
                show_extra(stored)
            return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale = [setup.temperatures[expert] for expert in dumps.EXPERTS]
    context = setup.context_stats is not None
    standardiser = training.Standardiser.from_stats(setup.stats, device, setup.context_stats)
    weights = torch.tensor(class_weights.log_weights(TRAIN_ROLE), dtype=torch.float32, device=device)

    found: dict[str, neighbours.Neighbours] = {}   # baseline 7: the neighbours of every training scan, found once
    around: dict[str, np.ndarray] = {}            # the neighbourhood ablation: every point's neighbours, found once

    def load(name: str) -> data.Frame:
        frame = data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name))
        if context:
            frame.neighbourhood = around[name] if name in around else neighbours.every_point(frame.xyz)
            if with_neighbours:   # baseline 7's own neighbours, the same as those it finds without the ablation
                frame.neighbours = neighbours.disputed_among(frame.neighbourhood, frame.logps, scale)
        elif with_neighbours:
            frame.neighbours = found.get(name) or neighbours.of_frame(frame.xyz, frame.logps, scale)
        return frame

    def to_points(frame: data.Frame) -> training.Points:
        return training.points_of(frame, scale, standardiser, device)

    if context:
        # every scan is read 20 times in training; the neighbours of its points are found once, with many threads
        started = time.time()

        def search_all(name: str) -> tuple[str, np.ndarray]:
            frame = data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name))
            return name, neighbours.every_point(frame.xyz)

        with ThreadPoolExecutor(max_workers=max(1, 2 * args.workers)) as pool:
            around.update(pool.map(search_all, train_frames))
        print(f"the {neighbours.K} nearest neighbours of every point of the {len(train_frames)} training scans found in "
              f"{time.time() - started:.0f} s: {sum(len(index) for index in around.values()):,} points, "
              f"{sum(index.nbytes for index in around.values()) / 2**30:.2f} GiB kept", flush=True)
    elif with_neighbours:
        # every scan is read 20 times in training; its neighbours are found once, with many threads, and kept as int32
        started = time.time()

        def search(name: str) -> tuple[str, neighbours.Neighbours]:
            frame = data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name))
            result = neighbours.of_frame(frame.xyz, frame.logps, scale)
            return name, neighbours.Neighbours(result.rows.astype(np.int32), result.index.astype(np.int32))

        with ThreadPoolExecutor(max_workers=max(1, 2 * args.workers)) as pool:
            found.update(pool.map(search, train_frames))
        rows = sum(len(item.rows) for item in found.values())
        print(f"disputed points of the {len(train_frames)} training scans and their {neighbours.K} nearest neighbours "
              f"found in {time.time() - started:.0f} s: {rows:,} points, "
              f"{sum(item.rows.nbytes + item.index.nbytes for item in found.values()) / 2**30:.2f} GiB kept", flush=True)

    torch.manual_seed(args.seed)
    model = models.build(method, context=context, **(model_options or {})).to(device)
    parameters = models.parameter_count(model)
    print(f"model: {parameters:,} parameters, on {device}", flush=True)
    started = time.time()
    try:
        history = training.train(model, train_frames, load, to_points, make_objective(weights), epochs=args.epochs,
                                 frames_per_step=args.frames_per_step, learning_rate=args.learning_rate,
                                 weight_decay=args.weight_decay, seed=args.seed, workers=args.workers,
                                 max_minutes=args.max_minutes)
    except training.TooLong as error:
        print(f"STOP: {error}. Nothing was saved. Agree on the run in the chat first, then raise --max-minutes.")
        return 1
    train_seconds = time.time() - started

    evaluator = metrics.Evaluator(per_frame=True)
    observer = make_observer() if make_observer is not None else None
    started = time.time()
    for done, frame in enumerate(data.read_ahead(dev_frames, load, workers=args.workers), start=1):
        points = training.labelled(to_points(frame))
        keep = frame.target != metrics.IGNORE
        prob = training.predict(model, points)
        evaluator.add(frame.target[keep], frame.xyz[keep], prob=prob.numpy(), group=frame.sequence)
        if observer is not None:
            observer.add(model, points, prob.argmax(dim=1).to(device))
        if done % 200 == 0 or done == len(dev_frames):
            print(f"  scoring {DEV_ROLE}: {done}/{len(dev_frames)} frames, {(time.time() - started) / done:.3f} s per frame",
                  flush=True)
    result = evaluator.summary()

    report = {"run": run, "method": method, "seed": args.seed, "sample_only": sample, "recipe": recipe,
              "recipe_sha256": recipe_sha, "parameters": parameters, "history": history,
              "train_seconds": round(train_seconds, 1), "eval_seconds": round(time.time() - started, 1),
              "device": device, "dev_role": DEV_ROLE, "dev_frames": len(dev_frames), "dev": result, "sources": setup.sources,
              "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    if observer is not None:
        report.update(observer.report())
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "method": method, "recipe": recipe, "recipe_sha256": recipe_sha},
               folder / "model.pt")
    write_json(folder / "report.json", report)
    np.save(folder / "dev_frame_confusions.npy", np.stack(evaluator.per_frame))   # for the block bootstrap (PLAN §9)

    print(f"\n=== {run} on {DEV_ROLE}: {len(dev_frames)} frames, {result['points']:,} scored points"
          + (" (A SAMPLE of both splits: a test, not a result)" if sample else "") + " ===")
    print(f"{title}, seed {args.seed}: {parameters:,} parameters, trained {train_seconds / 60:.1f} min on "
          f"{len(train_frames)} frames of {TRAIN_ROLE}; loss of the first and the last epoch: "
          f"{history[0]['loss']:.4f} and {history[-1]['loss']:.4f}")
    print_scores(result, cfg)
    if show_extra is not None:
        show_extra(report)
    print(f"written: {folder}")
    if setup.upload:
        hf_store.upload("checkpoints", {in_repo[name]: folder / name for name in in_repo})
        print(f"uploaded to the checkpoint repo under {RUNS}/{run}/")
    else:
        print("not uploaded" + (" (a run on samples is never uploaded)" if sample else ""))
    return 0
