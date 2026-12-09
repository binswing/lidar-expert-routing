"""Train baseline 7, AMVNet-style refinement, on router_train and score it on router_dev (docs/PLAN.md §8).

    python scripts/train_amvnet.py --seed 0

Where the two experts agree (the cosine similarity of their distributions at their
temperatures is at least 0.85), the prediction is their renormalised geometric
mean. Every other point, a "disputed" one, goes to a small head (router/models.py:
AMVNetHead) that reads both experts' distributions, its position and intensity, and
the distributions and offsets of its 15 nearest neighbours in the scan
(router/neighbours.py). Only the head is trained, with L_seg on the whole
prediction of a scan, so only the disputed points carry a gradient.

Everything else is as for the stacking baselines (scripts/_fusion_run.py): the
plan's training defaults and seeds, router_dev scored once after training, the run
stored in the checkpoint repo under router/runs/amvnet-seed<seed>/ and reported
from there when the script is called again. Besides the scores, a run reports how
many points were disputed and how often the head and the geometric mean are right
on them.

With --neighbourhood (the RQ2 ablation per-point vs neighbourhood, scripts/neighbourhood.py)
the head also reads the 76 neighbourhood inputs of the disputed point, 118 inputs of the
point itself, and the run is named amvnet-neighbourhood-seed<seed>. Its disputed points
and their neighbours are the same as without it.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from router import models, neighbours, runs, training  # noqa: E402
from scripts import _fusion_run  # noqa: E402
from scripts._common import run_masked  # noqa: E402


class Observer:
    """Counts, over the scored scans, the disputed points and how often each prediction is right on them."""

    def __init__(self):
        self.points = self.disputed = self.head_right = self.mean_right = 0

    @torch.no_grad()
    def add(self, model, points: training.Points, pred: torch.Tensor) -> None:
        head, target = points.head, points.target
        self.points += len(target)
        self.disputed += int(head.sum())
        self.head_right += int((pred[head] == target[head]).sum())
        self.mean_right += int((points.base[head].argmax(dim=1) == target[head]).sum())

    def report(self) -> dict:
        def share(part: int, whole: int):
            return part / whole if whole else None
        return {"disputed": {"points": self.disputed, "share_of_points": share(self.disputed, self.points),
                             "right_with_head": share(self.head_right, self.disputed),
                             "right_with_geometric_mean": share(self.mean_right, self.disputed)}}


def show_disputed(report: dict) -> None:
    row = report["disputed"]

    def percent(value):
        return "n/a" if value is None else f"{100 * value:.1f}%"

    print(f"disputed points (cosine similarity of the experts below {neighbours.AGREEMENT}): {row['points']:,}, "
          f"{percent(row['share_of_points'])} of the scored points; right there with the head {percent(row['right_with_head'])}, "
          f"with the geometric mean {percent(row['right_with_geometric_mean'])}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    _fusion_run.add_arguments(parser)
    args = parser.parse_args()
    setup = _fusion_run.prepare(args)
    if setup is None:
        return 1
    point_inputs = (f"the point's 42 inputs (both q_k, xyz / {training.XYZ_SCALE:g} m, intensity)" if not args.neighbourhood
                    else f"the point's {models.HEAD_POINT_INPUTS + models.CONTEXT_INPUTS} inputs (both q_k, "
                         f"xyz / {training.XYZ_SCALE:g} m, intensity, the {models.CONTEXT_INPUTS} neighbourhood inputs)")
    recipe = _fusion_run.base_recipe(
        args, setup, "amvnet",
        model=(f"agreeing points: softmax(mean_k ln q_k); disputed points (cosine similarity of q_1 and q_2 below "
               f"{neighbours.AGREEMENT}): shared MLP 41 -> 64 -> 64, ReLU, over the {neighbours.K} nearest other points "
               f"of the scan (both q_k, offset in m), max-pool, then one linear layer from {point_inputs} and the pooled "
               "64 to 19"),
        loss=("per scan: cross-entropy weighted by -ln f_c of router_train, plus Lovasz-Softmax; labelled points only; "
              "on the whole prediction, so only the disputed points carry a gradient"))
    recipe.update(agreement=neighbours.AGREEMENT, neighbours=neighbours.K, xyz_scale_m=training.XYZ_SCALE)
    title = "amvnet (baseline 7)" + (f", with the {models.CONTEXT_INPUTS} neighbourhood inputs" if args.neighbourhood else "")
    return _fusion_run.execute(args, setup, run=args.run or runs.learned_name("amvnet", args.seed, args.neighbourhood),
                               method="amvnet", title=title, recipe=recipe, make_objective=training.segmentation_objective,
                               make_observer=Observer, show_extra=show_disputed, with_neighbours=True)


if __name__ == "__main__":
    sys.exit(run_masked(main))
