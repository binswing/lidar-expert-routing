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

With --neighbourhood (the RQ2 ablation per-point vs neighbourhood, scripts/neighbourhood.py)
the model also reads the 76 neighbourhood inputs, 127 inputs in all, and the run is
named <method>-neighbourhood-seed<seed>.

Needs the scans, labels and both experts' outputs for router_train and router_dev
on disk; the temperatures and the input statistics are fetched from the checkpoint
repo if they are not there. Uses the GPU if there is one. The steps shared with
scripts/train_router.py are in scripts/_fusion_run.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from router import models, runs, training  # noqa: E402
from scripts import _fusion_run  # noqa: E402
from scripts._common import run_masked  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=models.STACKING_METHODS)
    _fusion_run.add_arguments(parser)
    args = parser.parse_args()
    setup = _fusion_run.prepare(args)
    if setup is None:
        return 1
    inputs = models.STACKING_INPUTS + (models.CONTEXT_INPUTS if args.neighbourhood else 0)
    recipe = _fusion_run.base_recipe(
        args, setup, args.method,
        model=f"MLP {inputs} -> 128 -> 128 -> 19, ReLU" + ("; added to the mean of ln q_k; last layer starts at zero"
                                                           if args.method == "stacking_residual" else ""),
        loss="per scan: cross-entropy weighted by -ln f_c of router_train, plus Lovasz-Softmax; labelled points only")
    title = args.method + (f", with the {models.CONTEXT_INPUTS} neighbourhood inputs ({inputs} inputs)"
                           if args.neighbourhood else "")
    return _fusion_run.execute(args, setup, run=args.run or runs.learned_name(args.method, args.seed, args.neighbourhood),
                               method=args.method, title=title, recipe=recipe,
                               make_objective=training.segmentation_objective)


if __name__ == "__main__":
    sys.exit(run_masked(main))
