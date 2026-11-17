"""Fit the weights of baselines 4 and 5 on router_train (docs/PLAN.md §8).

    python scripts/fit_weights.py

Baseline 4 (class-wise static weights) gives each expert one weight per class;
baseline 5 (global learned weights) gives each expert one weight. Both mix the
experts' distributions at their temperatures, softmax(logp_k / T_k), and both are
fitted by NLL on every labelled point of router_train, the experts frozen
(router/weights.py). The fit is deterministic, so there is no seed.

Writes results/router/weights.json and uploads it to the private checkpoint repo
as router/weights.json; scripts/eval_fusion.py --weights scores both baselines with
it. With --frames-per-role the fit uses a sample of the split: for tests only,
never uploaded.

Safe to repeat: if the checkpoint repo already holds weights for these expert
checkpoints and temperatures, fitted with the settings of router/weights.py
(FIT_SETTINGS), they are fetched and nothing is fitted (--force fits again). Weights
fitted with other settings are fitted again and replaced. Needs the scans' labels and both experts' outputs on disk; uses the GPU if
there is one (both experts' outputs for router_train take about 26 GB there).
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from router import files, weights  # noqa: E402
from scripts import _fusion_run, fit_temperatures, hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLE = "router_train"   # PLAN §8: learned baselines are fitted here and nowhere else


def show(fitted: dict) -> None:
    experts = list(dumps.EXPERTS)
    first = experts[0]
    print(f"temperatures: " + ", ".join(f"{expert} {fitted['temperatures'][expert]:.4f}" for expert in experts))
    glob = fitted["global_weights"]
    print(f"{weights.METHODS['global_weights']}: " + ", ".join(f"{expert} {glob['weights'][expert]:.4f}" for expert in experts)
          + f" | NLL {glob['nll_start']:.4f} at the start (the mean of probabilities) -> {glob['nll_fitted']:.4f} | "
          f"{glob['evaluations']} evaluations, {glob['seconds']:.0f} s")
    per_class = fitted["class_weights"]
    print(f"{weights.METHODS['class_weights']}: NLL {per_class['nll_start']:.4f} at the start -> {per_class['nll_fitted']:.4f} | "
          f"{per_class['evaluations']} evaluations, {per_class['seconds']:.0f} s")
    names = metrics.load_config()["class_names"]
    for method in ("global_weights", "class_weights"):
        entry = fitted[method]
        if "iterations" in entry:
            print(f"  {method}: {entry['iterations']} LBFGS iterations of at most "
                  f"{fitted.get('fit_settings', {}).get('max_iterations')}"
                  + (" (THE CAP WAS REACHED: the fit may not have settled)" if entry["reached_cap"] else "")
                  + f"; largest gradient at the end {entry['largest_gradient']:.2e}")
    fixed = per_class.get("fixed_classes") or []
    if fixed:
        print("  classes without a labelled point in " + fitted["role"] + ", whose weights stay at 1/2: "
              + ", ".join(names[c] for c in fixed))
    print(f"  weight on {first} per class (the other expert has 1 minus this):")
    values = per_class["weights"][first]
    for row in range(0, len(names), 5):
        print("  " + " | ".join(f"{name} {value:.3f}" for name, value in zip(names[row:row + 5], values[row:row + 5])))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--temperatures", type=Path, metavar="FILE", help="default: results/router/temperatures.json")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="fit on N frames spread evenly over router_train (a test, not the fit; never uploaded)")
    parser.add_argument("--no-upload", action="store_true", help="write the result locally only")
    parser.add_argument("--force", action="store_true", help="fit again even if the checkpoint repo holds weights")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()

    frames = dumps.sample_frames(ROLE, args.frames_per_role)
    splits.check_not_expert(frames)
    sample = len(frames) < len(splits.frames(ROLE))
    upload = not (args.no_upload or sample)
    for expert in dumps.EXPERTS:
        missing = [f for f in frames if not dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f)).exists()]
        if missing:
            print(f"STOP: {len(missing)} of {len(frames)} frames of {ROLE} have no {expert} output under {args.dumps}. "
                  f"Get them first (scripts/restore_dumps.py --experts {' '.join(dumps.EXPERTS)} --roles {ROLE}).")
            return 1
    sources = files.expert_sources(args.dumps)
    temperature_file = _fusion_run.fitted_file(args.temperatures, files.TEMPERATURES)
    temperatures, refusal = files.read_temperatures(temperature_file, sources)
    if refusal is None and not sample and json.loads(temperature_file.read_text(encoding="utf-8")).get("sample_only"):
        refusal = f"{temperature_file} was fitted on a sample of router_train; the real fit needs the real temperatures"
    if refusal:
        print("STOP: " + refusal)
        return 1
    if upload:
        found = hf_store.check("checkpoints", write=True)
        print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)
        if files.WEIGHTS in set(hf_store.listing("checkpoints")) and not args.force:
            stored_file = hf_store.download("checkpoints", files.WEIGHTS, results_dir("router").parent)
            stored, refusal = files.read_weights(stored_file, sources, temperatures)
            if refusal is None and stored.get("fit_settings") != weights.FIT_SETTINGS:
                refusal = "fitted with other settings than those of router/weights.py"
            if refusal is None and not stored.get("sample_only"):
                print("\n=== the checkpoint repo already holds the weights of baselines 4 and 5 for these checkpoints and "
                      "temperatures; nothing was fitted ===")
                show(stored)
                print(f"(fetched to {stored_file}; --force fits again)")
                return 0
            print(f"the weights in the checkpoint repo cannot be used ({refusal or 'fitted on a sample'}); fitting again",
                  flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"fitting on {len(frames)} frames of {ROLE}" + (" (A SAMPLE of the split)" if sample else "") + f", on {device}",
          flush=True)
    started = time.time()
    logps, target = [], None
    for expert in dumps.EXPERTS:
        logp, labels = fit_temperatures.load(args.dumps, args.data_root, expert, frames, device, args.workers)
        if target is not None and not torch.equal(labels, target):
            raise dumps.DumpError("the two experts' outputs do not cover the same labelled points")
        logps.append(logp)
        target = labels
    print(f"  {len(target):,} labelled points of both experts loaded in {time.time() - started:.0f} s", flush=True)
    scale = [temperatures[expert] for expert in dumps.EXPERTS]
    fitted = {"sample_only": sample, "role": ROLE, "frames": len(frames), "points": len(target), "sources": sources,
              "temperatures": temperatures, "device": device, "fit_settings": weights.FIT_SETTINGS,
              "fitted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    for method in ("global_weights", "class_weights"):
        started = time.time()
        result = weights.fit(method, logps, target, scale, log=lambda line: print(line, flush=True))
        fitted[method] = {"weights": dict(zip(dumps.EXPERTS, result["weights"])), "nll_start": result["nll_start"],
                          "nll_fitted": result["nll_fitted"], "evaluations": result["evaluations"],
                          "iterations": result["iterations"], "reached_cap": result["reached_cap"],
                          "largest_gradient": result["largest_gradient"], "fixed_classes": result["fixed_classes"],
                          "seconds": round(time.time() - started, 1)}
        print(f"  {method}: NLL {result['nll_start']:.4f} -> {result['nll_fitted']:.4f}, {result['evaluations']} evaluations, "
              f"{time.time() - started:.0f} s", flush=True)

    path = results_dir("router") / "weights.json"
    write_json(path, fitted)
    print(f"\n=== weights of baselines 4 and 5 fitted on {ROLE}: {len(frames)} frames, {len(target):,} labelled points"
          + (" (A SAMPLE of the split: a test, not the fit)" if sample else "") + " ===")
    show(fitted)
    print(f"written: {path}")
    if upload:
        hf_store.upload("checkpoints", {files.WEIGHTS: path})
        print(f"uploaded to the checkpoint repo as {files.WEIGHTS}")
    else:
        print("not uploaded" + (" (a fit on a sample is never uploaded)" if sample else ""))
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
