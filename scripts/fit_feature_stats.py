"""Mean and standard deviation of every router input on router_train (docs/PLAN.md §7).

    python scripts/fit_feature_stats.py

Computes the 13 inputs of router/features.py for every point of every router_train
scan, from the experts' stored outputs at the fitted temperatures, and records the
mean, standard deviation, smallest and largest value of each. Models see the inputs
standardised with these numbers, on every split. No label is read.

It records the same four numbers for each of the 38 values ln q_k(c), the experts'
log-probabilities at their temperatures, which the stacking baselines read as well.

Writes results/router/feature_stats.json and uploads it to the private checkpoint
repo as router/feature_stats.json. The file names the expert checkpoints and the
temperatures it belongs to. With --frames-per-role the statistics come from a sample
of the split: for tests only, never uploaded.

With --unit-temperatures both experts are taken at T = 1 instead of their fitted
temperatures, for the RQ2 ablation "T_k = 1" (PLAN §10): written as
results/router/feature_stats_t1.json and stored as router/feature_stats_t1.json.
The fitted temperatures are then not read.

Safe to repeat: if the checkpoint repo already holds statistics for these expert
checkpoints, temperatures and inputs, they are fetched and nothing is computed
(--force computes again). Trained models are tied to the exact file.

Needs the scans and both experts' outputs for router_train on disk, and the
temperatures (results/router/temperatures.json, fetched from the checkpoint repo if
it is not there). Uses the GPU if there is one.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import dumps, splits  # noqa: E402
from router import data, features, files  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLE = "router_train"   # PLAN §7: the statistics are fitted here and nowhere else


def frame_features(frame: data.Frame, temperatures: list[float], device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """The (N, 13) inputs of one frame and its (N, 38) log-probabilities at the temperatures, on `device`."""
    log_q = features.tempered([torch.from_numpy(logp).to(device) for logp in frame.logps], temperatures)
    inputs = features.compute(log_q, torch.from_numpy(frame.xyz).to(device), torch.from_numpy(frame.intensity).to(device),
                              torch.from_numpy(frame.lost_pixel).to(device))
    return inputs, features.log_q_table(log_q)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--temperatures", type=Path, metavar="FILE",
                        help="temperatures.json of scripts/fit_temperatures.py (default: results/router/temperatures.json, "
                             "fetched from the checkpoint repo if it is not there)")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="use N frames spread evenly over router_train (a test; never uploaded)")
    parser.add_argument("--no-upload", action="store_true", help="write the result locally only")
    parser.add_argument("--force", action="store_true", help="compute again even if the checkpoint repo holds the statistics")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    parser.add_argument("--unit-temperatures", action="store_true",
                        help=f"T = 1 for both experts (the RQ2 ablation 'T_k = 1'); stored as {files.FEATURE_STATS_UNIT}")
    args = parser.parse_args()
    if args.unit_temperatures and args.temperatures is not None:
        print("STOP: --temperatures has no use with --unit-temperatures, which takes T = 1 for both experts")
        return 1
    name_in_repo = files.FEATURE_STATS_UNIT if args.unit_temperatures else files.FEATURE_STATS

    frames = dumps.sample_frames(ROLE, args.frames_per_role)
    splits.check_not_expert(frames)
    sample = len(frames) < len(splits.frames(ROLE))
    upload = not (args.no_upload or sample)
    needed = [(expert, extra) for expert in dumps.EXPERTS for extra in (None, *dumps.EXTRAS[expert])]
    missing = [f for f in frames if not all(dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f), extra=extra).exists()
                                            for expert, extra in needed)]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} frames of {ROLE} lack an expert output under {args.dumps}, "
              f"e.g. {missing[0]}. Get them first (scripts/restore_dumps.py --experts {' '.join(dumps.EXPERTS)} "
              f"--roles {ROLE}).")
        return 1
    sources = files.expert_sources(args.dumps)

    if args.unit_temperatures:
        temperatures, refusal = {expert: 1.0 for expert in dumps.EXPERTS}, None
    else:
        temperature_file = args.temperatures or results_dir("router") / "temperatures.json"
        if not temperature_file.exists() and args.temperatures is None:
            hf_store.check("checkpoints", write=False)
            hf_store.download("checkpoints", files.TEMPERATURES, results_dir("router").parent)
            print(f"temperatures fetched from the checkpoint repo ({files.TEMPERATURES})", flush=True)
        temperatures, refusal = files.read_temperatures(temperature_file, sources)
        if refusal is None and json.loads(temperature_file.read_text(encoding="utf-8")).get("sample_only") and not sample:
            refusal = (f"{temperature_file} holds temperatures from a sample fit; the statistics of the whole split "
                       "need the real ones")
    if refusal:
        print("STOP: " + refusal)
        return 1
    if upload:
        found = hf_store.check("checkpoints", write=True)
        print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)
        if name_in_repo in set(hf_store.listing("checkpoints")) and not args.force:
            stored_file = hf_store.download("checkpoints", name_in_repo, results_dir("router").parent)
            stored, refusal = files.read_feature_stats(stored_file, sources, temperatures, features.NAMES)
            if refusal is None and not stored.get("sample_only"):
                print(f"\n=== the checkpoint repo already holds these statistics ({stored['points']:,} points of "
                      f"{stored['frames']} frames); nothing was computed ===")
                print(f"fetched to {stored_file}; --force computes again")
                return 0
            print(f"the statistics in the checkpoint repo cannot be used ({refusal}); computing them", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale = [temperatures[expert] for expert in dumps.EXPERTS]
    print(f"router inputs of {len(frames)} frames of {ROLE}" + (" (A SAMPLE of the split)" if sample else "")
          + f", on {device}; temperatures: " + ", ".join(f"{e} {temperatures[e]:.4f}" for e in dumps.EXPERTS)
          + (" (T = 1 for both: the RQ2 ablation)" if args.unit_temperatures else ""), flush=True)
    statistics = features.Statistics(device=device)
    log_q_statistics = features.Statistics(size=len(dumps.EXPERTS) * dumps.NUM_CLASSES, device=device)
    started = time.time()
    loaded = data.read_ahead(frames, lambda name: data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name)),
                             workers=args.workers)
    for done, frame in enumerate(loaded, start=1):
        inputs, log_q = frame_features(frame, scale, device)
        statistics.add(inputs)
        log_q_statistics.add(log_q)
        if done % 500 == 0 or done == len(frames):
            print(f"  {done}/{len(frames)} frames, {(time.time() - started) / done:.3f} s per frame", flush=True)

    result = statistics.result()
    report = {"role": ROLE, "frames": len(frames), "sample_only": sample, "features": list(features.NAMES), **result,
              "log_q": {"order": [f"{expert}:{c}" for expert in dumps.EXPERTS for c in range(dumps.NUM_CLASSES)],
                        **log_q_statistics.result()},
              "temperatures": temperatures, "sources": sources, "voxel_m": features.VOXEL_M,
              "seconds": round(time.time() - started, 1)}
    if args.unit_temperatures:
        report["unit_temperatures"] = True
    stem = Path(name_in_repo).stem   # feature_stats or feature_stats_t1
    path = results_dir("router") / (f"{stem}_sample.json" if sample else f"{stem}.json")
    write_json(path, report)

    print(f"\n=== router inputs on {ROLE}: {len(frames)} frames, {result['points']:,} points"
          + (" (A SAMPLE of the split, not its statistics)" if sample else "") + " ===")
    print(f"{'input':<20}{'mean':>12}{'std':>12}{'min':>12}{'max':>12}")
    for index, name in enumerate(features.NAMES):
        print(f"{name:<20}" + "".join(f"{result[key][index]:>12.4f}" for key in ("mean", "std", "min", "max")))
    log_q_result = report["log_q"]
    for number, expert in enumerate(dumps.EXPERTS):
        part = slice(number * dumps.NUM_CLASSES, (number + 1) * dumps.NUM_CLASSES)
        print(f"ln q of {expert}, over its {dumps.NUM_CLASSES} classes: mean {min(log_q_result['mean'][part]):.2f} to "
              f"{max(log_q_result['mean'][part]):.2f}, std {min(log_q_result['std'][part]):.2f} to "
              f"{max(log_q_result['std'][part]):.2f}, smallest value {min(log_q_result['min'][part]):.1f}")
    print(f"written: {path}")
    if upload:
        hf_store.upload("checkpoints", {name_in_repo: path})
        print(f"uploaded to the checkpoint repo as {name_in_repo}")
    else:
        print("not uploaded" + (" (statistics of a sample are never uploaded)" if sample else ""))
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
