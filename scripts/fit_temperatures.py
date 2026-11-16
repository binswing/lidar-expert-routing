"""Fit one temperature per expert on router_train (docs/PLAN.md §7).

    python scripts/fit_temperatures.py

For each expert: take its stored outputs for every labelled point of router_train
and find the temperature T that minimises the NLL of softmax(logp / T), with LBFGS
(router/temperature.py). The experts stay frozen and no other split is looked at.

T above 1 means the expert was too sure of itself; its distributions get flatter.
The most likely class of a point never changes, so no IoU changes.

Writes results/router/temperatures.json and uploads it to the private checkpoint
repo as router/temperatures.json, where later sessions find it. With
--frames-per-role the fit uses a sample of the split: for tests only, never uploaded.

Safe to repeat: if the checkpoint repo already holds temperatures for these expert
checkpoints, they are fetched and nothing is fitted (--force fits again). Everything
trained later depends on these two numbers, so they must not change by accident.
Needs the scans' labels and both experts' outputs on disk; uses the GPU if there is one.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import compact, dumps, splits  # noqa: E402
from router import files, temperature  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLE = "router_train"                      # PLAN §7: the temperatures are fitted here and nowhere else
IN_REPO = "router/temperatures.json"


def labelled_rows(dump_root: Path, data_root: Path, expert: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(stored log-probabilities, train ids) of the labelled points of one frame. Runs in a worker thread."""
    sequence, frame = splits.parse_frame_id(name)
    label_file = Path(str(dumps.scan_path(data_root, sequence, frame)).replace("velodyne", "labels")).with_suffix(".label")
    target = metrics.train_ids(compact.map_labels(np.fromfile(label_file, dtype="<u4")))
    logp = dumps.read_frame(dump_root, expert, sequence, frame)
    if len(logp) != len(target):
        raise dumps.DumpError(f"{name}: {len(logp)} {expert} output rows for {len(target)} labels")
    keep = target != metrics.IGNORE
    return logp[keep], target[keep].astype(np.int64)


def load(dump_root: Path, data_root: Path, expert: str, frames: list[str], device: str, workers: int):
    """Every labelled point of `frames`: log-probabilities as stored (float16, (M, 19)) and class ids ((M,)), on `device`."""
    logps, targets = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for logp, target in pool.map(lambda name: labelled_rows(dump_root, data_root, expert, name), frames):
            logps.append(torch.from_numpy(logp).to(device))
            targets.append(torch.from_numpy(target).to(device))
    return torch.cat(logps), torch.cat(targets)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="fit on N frames spread evenly over router_train (a test, not the fit; never uploaded)")
    parser.add_argument("--no-upload", action="store_true", help="write the result locally only")
    parser.add_argument("--force", action="store_true", help="fit again even if the checkpoint repo holds temperatures")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()

    frames = dumps.sample_frames(ROLE, args.frames_per_role)
    splits.check_not_expert(frames)
    sample = len(frames) < len(splits.frames(ROLE))
    upload = not (args.no_upload or sample)
    sources = {}
    for expert in dumps.EXPERTS:
        missing = [f for f in frames if not dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f)).exists()]
        source_file = args.dumps / expert / "source.json"
        if missing or not source_file.exists():
            print(f"STOP: {len(missing)} of {len(frames)} frames of {ROLE} have no {expert} output under {args.dumps}"
                  + ("" if source_file.exists() else " (and there is no source.json)") + ". Get them first "
                  f"(scripts/restore_dumps.py --experts {' '.join(dumps.EXPERTS)} --roles {ROLE}).")
            return 1
        sources[expert] = json.loads(source_file.read_text(encoding="utf-8"))
        if sources[expert].get("untrained"):
            print(f"STOP: the {expert} outputs under {args.dumps} come from untrained weights.")
            return 1
    if upload:
        found = hf_store.check("checkpoints", write=True)
        print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)
        if IN_REPO in set(hf_store.listing("checkpoints")) and not args.force:
            stored_file = hf_store.download("checkpoints", IN_REPO, results_dir("router").parent)
            stored, refusal = files.read_temperatures(stored_file, sources)
            if refusal is None and not json.loads(stored_file.read_text(encoding="utf-8")).get("sample_only"):
                print(f"\n=== the checkpoint repo already holds the temperatures of these checkpoints; nothing was fitted ===")
                print(", ".join(f"{expert}: T = {stored[expert]:.4f}" for expert in dumps.EXPERTS)
                      + f" (fetched to {stored_file}; --force fits again)")
                return 0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"fitting on {len(frames)} frames of {ROLE}" + (" (A SAMPLE of the split)" if sample else "")
          + f", on {device}", flush=True)
    fitted = {}
    for expert in dumps.EXPERTS:
        started = time.time()
        logp, target = load(args.dumps, args.data_root, expert, frames, device, args.workers)
        loaded = time.time()
        result = temperature.fit(logp, target)
        del logp, target
        if device == "cuda":
            torch.cuda.empty_cache()
        fitted[expert] = {**result, "source": sources[expert], "load_seconds": round(loaded - started, 1),
                          "fit_seconds": round(time.time() - loaded, 1)}
        print(f"  {expert}: T = {result['temperature']:.4f} | NLL {result['nll_before']:.4f} at T = 1, "
              f"{result['nll_after']:.4f} at the fitted T | {result['points']:,} labelled points, "
              f"{result['evaluations']} evaluations, loaded in {loaded - started:.0f} s, fitted in "
              f"{time.time() - loaded:.0f} s", flush=True)

    report = {"role": ROLE, "frames": len(frames), "sample_only": sample,
              "method": "LBFGS on ln T from T = 1; mean NLL of softmax(logp / T) over the labelled points",
              "experts": fitted}
    path = results_dir("router") / ("temperatures_sample.json" if sample else "temperatures.json")
    write_json(path, report)

    print(f"\n=== temperatures fitted on {ROLE}: {len(frames)} frames"
          + (" (A SAMPLE of the split, not the fit)" if sample else "") + " ===")
    for expert, result in fitted.items():
        direction = ("was too sure: its distributions get flatter" if result["temperature"] > 1 else
                     "was too cautious: its distributions get sharper")
        print(f"{expert} (checkpoint {str(result['source'].get('checkpoint_sha256'))[:12]}, epoch {result['source'].get('epoch')}): "
              f"T = {result['temperature']:.4f}, NLL {result['nll_before']:.4f} -> {result['nll_after']:.4f}; the expert {direction}")
    print(f"written: {path}")
    if upload:
        hf_store.upload("checkpoints", {IN_REPO: path})
        print(f"uploaded to the checkpoint repo as {IN_REPO}")
    else:
        print("not uploaded" + (" (a sample fit is never uploaded)" if sample else ""))
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
