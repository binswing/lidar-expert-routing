"""Mean and standard deviation of the 76 neighbourhood inputs on router_train (docs/PLAN.md §7, §10).

    python scripts/fit_neighbourhood_stats.py

For the RQ2 ablation "per-point vs neighbourhood": for every point of every
router_train scan, the mean and the largest value of each expert's q_k(c) (at the
fitted temperatures) over its 15 nearest other points of the scan, labelled or not
(router/features.py `context`, router/neighbours.py `every_point`). Records the mean,
standard deviation, smallest and largest value of each of the 76 columns, and how far
from the mean, in standard deviations, the values of router_train reach. Models see
the inputs standardised with these numbers, on every split. No label is read.

Writes results/router/feature_stats_neighbourhood.json and uploads it to the private
checkpoint repo as router/feature_stats_neighbourhood.json. The file names the expert
checkpoints, the temperatures and the number of neighbours it belongs to. With
--frames-per-role the statistics come from a sample of the split: for tests only,
never uploaded.

Safe to repeat: if the checkpoint repo already holds statistics for these expert
checkpoints, temperatures and inputs, they are fetched and nothing is computed
(--force computes again). Trained models are tied to the exact file.

Needs the scans and both experts' outputs for router_train on disk, and the
temperatures (fetched from the checkpoint repo if they are not there). The neighbour
search runs on the CPU in the reading threads; the rest on the GPU if there is one.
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
from router import data, features, files, neighbours  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLE = "router_train"   # PLAN §7: the statistics are fitted here and nowhere else


def reach_in_std(result: dict) -> list[float]:
    """Per column, how far from the mean the values reach, in standard deviations, on whichever side is farther;
    0 for a column that never varies. `result` is features.Statistics.result()."""
    return [max((high - mean) / std, (mean - low) / std) if std > 0 else 0.0
            for mean, std, low, high in zip(result["mean"], result["std"], result["min"], result["max"])]


def frame_context(frame: data.Frame, temperatures: list[float], device: str) -> torch.Tensor:
    """The (N, 76) neighbourhood inputs of one frame, not standardised; its neighbours must be set (`load`)."""
    log_q = features.tempered([torch.from_numpy(logp).to(device) for logp in frame.logps], temperatures)
    return features.context(log_q, torch.from_numpy(frame.neighbourhood).to(device))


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
    parser.add_argument("--workers", type=int, default=8,
                        help="parallel readers of the per-frame files; the neighbour search uses twice as many threads")
    args = parser.parse_args()
    name_in_repo = files.FEATURE_STATS_CONTEXT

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
            stored, refusal = files.read_context_stats(stored_file, sources, temperatures, features.CONTEXT_NAMES,
                                                       neighbours.K)
            if refusal is None and not stored.get("sample_only"):
                print(f"\n=== the checkpoint repo already holds these statistics ({stored['points']:,} points of "
                      f"{stored['frames']} frames); nothing was computed ===")
                print(f"fetched to {stored_file}; --force computes again")
                return 0
            print(f"the statistics in the checkpoint repo cannot be used ({refusal}); computing them", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    scale = [temperatures[expert] for expert in dumps.EXPERTS]
    print(f"neighbourhood inputs of {len(frames)} frames of {ROLE}" + (" (A SAMPLE of the split)" if sample else "")
          + f", {neighbours.K} neighbours per point, on {device}; temperatures: "
          + ", ".join(f"{e} {temperatures[e]:.4f}" for e in dumps.EXPERTS), flush=True)

    def load(name: str) -> data.Frame:
        frame = data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name))
        frame.neighbourhood = neighbours.every_point(frame.xyz)
        return frame

    statistics = features.Statistics(size=len(features.CONTEXT_NAMES), device=device)
    started = time.time()
    for done, frame in enumerate(data.read_ahead(frames, load, workers=2 * args.workers), start=1):
        statistics.add(frame_context(frame, scale, device))
        if done % 500 == 0 or done == len(frames):
            print(f"  {done}/{len(frames)} frames, {(time.time() - started) / done:.3f} s per frame", flush=True)

    result = statistics.result()
    reach = reach_in_std(result)
    report ={"role": ROLE, "frames": len(frames), "sample_only": sample, "features": list(features.CONTEXT_NAMES),
              "neighbours": neighbours.K, **result, "reach_in_std": reach, "temperatures": temperatures, "sources": sources,
              "seconds": round(time.time() - started, 1)}
    path = results_dir("router") / ("feature_stats_neighbourhood_sample.json" if sample else "feature_stats_neighbourhood.json")
    write_json(path, report)

    print(f"\n=== neighbourhood inputs on {ROLE}: {len(frames)} frames, {result['points']:,} points, {neighbours.K} "
          f"neighbours each" + (" (A SAMPLE of the split, not its statistics)" if sample else "") + " ===")
    print("per expert and kind, over the 19 classes: the range of the means, of the standard deviations, and the largest")
    print("distance from the mean in standard deviations that a value of this split reaches (the class where it does)")
    for expert in dumps.EXPERTS:
        for kind in features.CONTEXT_KINDS:
            part = [i for i, name in enumerate(features.CONTEXT_NAMES) if name.startswith(f"{expert}_neighbours_{kind}_")]
            means, stds = [result["mean"][i] for i in part], [result["std"][i] for i in part]
            far = max(part, key=lambda i: reach[i])
            print(f"  {expert:<7}{kind:<5} mean {min(means):.4f} to {max(means):.4f} | std {min(stds):.4f} to {max(stds):.4f} "
                  f"| reach {reach[far]:.1f} ({features.CONTEXT_NAMES[far]})")
    print(f"written: {path}")
    if upload:
        hf_store.upload("checkpoints", {name_in_repo: path})
        print(f"uploaded to the checkpoint repo as {name_in_repo}")
    else:
        print("not uploaded" + (" (statistics of a sample are never uploaded)" if sample else ""))
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
