"""Train the router on router_train and score it on router_dev (docs/PLAN.md §7).

    python scripts/train_router.py --lambda-route 0.5 --tau 1

The router (router/models.py) reads the 13 router inputs of a point and gives each
expert a weight; the prediction is the weighted average of the two experts'
distributions at their temperatures. Its loss per scan, over the labelled points:

    L = L_seg + lambda_route * L_route + lambda_balance * L_bal

    L_seg    cross-entropy weighted by class, plus Lovasz-Softmax, on the fused prediction
    L_route  pulls the weights towards the expert that gave the true class more
             probability; --tau sets how sharply (small: all weight to the better expert)
    L_bal    acts only if, inside a range bin, one expert's mean weight falls so low that
             the entropy of the mean weights is below --balance-floor times ln 2

The lines printed per epoch show the three terms unweighted. Everything else is as
for the stacking baselines (scripts/_fusion_run.py): the plan's training defaults,
router_dev scored once after training, the run stored in the checkpoint repo under
router/runs/<run>/ and reported from there when the script is called again.

The grid of the plan is lambda_route in {0.1, 0.5, 1} times tau in {0.25, 1}, with
seeds 0, 1, 2. The default name of a run is router-lambda<lambda_route>-tau<tau>-seed<seed>
(router/runs.py). scripts/router_grid.py trains the whole grid and shows it together.

Two settings exist for the RQ2 ablations (PLAN §10; scripts/ablations.py trains them):
--without geometry|uncertainty leaves that group of inputs out (router/features.py
INPUT_GROUPS), and --unit-temperatures takes both experts at T = 1, for the inputs and
for the fused prediction, with the input statistics computed at T = 1
(scripts/fit_feature_stats.py --unit-temperatures). Either one shows in the run's name.

A third RQ2 ablation, per-point vs neighbourhood (scripts/neighbourhood.py trains it):
--neighbourhood adds the 76 neighbourhood inputs (router/features.py `context`), so the
router reads 89 inputs; the run is named router-lambda<..>-tau<..>-neighbourhood-seed<..>.
Its size control (scripts/neighbourhood.py trains it too): --hidden 92 widens both hidden
layers of the per-point router from 64 to 92, which gives it 10,030 parameters, about the
10,050 of the neighbourhood router; the run is named router-lambda<..>-tau<..>-hidden92-seed<..>.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import dumps  # noqa: E402
from router import diagnostics, features, models, runs, training  # noqa: E402
from scripts import _fusion_run  # noqa: E402
from scripts._common import run_masked  # noqa: E402

LAMBDA_BALANCE, BALANCE_FLOOR = runs.LAMBDA_BALANCE, runs.BALANCE_FLOOR   # the plan's defaults


class Observer:
    """Collects what the router did on every scored scan (router/diagnostics.py)."""

    def __init__(self):
        self.summary = diagnostics.RoutingSummary(list(training.range_edges()))

    @torch.no_grad()
    def add(self, model, points: training.Points, pred: torch.Tensor) -> None:
        weights = torch.exp(model.log_weights(model.read(points)))
        self.summary.add(weights, points.log_q, points.target, points.range_bin, pred)

    def report(self) -> dict:
        return {"routing": self.summary.result()}


def show_routing(report: dict) -> None:
    routing = report["routing"]
    first, second = routing["experts"]

    def weights(mean: dict) -> str:
        return " | ".join(f"{expert} {'n/a' if mean[expert] is None else format(mean[expert], '.3f')}" for expert in (first, second))

    def share(value: float | None) -> str:
        return "n/a" if value is None else f"{100 * value:.1f}%"

    print("mean weight per expert (the two weights of a point sum to 1):")
    print(f"  all points: {weights(routing['mean_weight'])}")
    for b in routing["range_bins"]:
        high = "+" if b["to_m"] is None else f"-{b['to_m']:g}"
        print(f"  {b['from_m']:g}{high} m: {weights(b['mean_weight'])}")
    print("by which expert's most likely class is the true one:")
    for name, row in routing["outcomes"].items():
        print(f"  {name.replace('_', ' ')}: {share(row['share_of_points'])} of the points | mean weight {weights(row['mean_weight'])}"
              f" | larger weight on {first} for {share(row['larger_weight_on'][first])}, on {second} for "
              f"{share(row['larger_weight_on'][second])} | fused prediction right for {share(row['fused_right'])}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lambda-route", type=float, required=True, help="weight of L_route (the plan's grid: 0.1, 0.5, 1)")
    parser.add_argument("--tau", type=float, required=True, help="sharpness of the routing targets (the plan's grid: 0.25, 1)")
    parser.add_argument("--lambda-balance", type=float, default=LAMBDA_BALANCE, help="weight of L_bal")
    parser.add_argument("--balance-floor", type=float, default=BALANCE_FLOOR,
                        help="L_bal acts below this share of the largest possible entropy, ln(number of experts)")
    parser.add_argument("--without", choices=runs.WITHOUT, help="leave this group of inputs out (an RQ2 ablation)")
    parser.add_argument("--unit-temperatures", action="store_true",
                        help="both experts at T = 1 instead of their fitted temperatures (an RQ2 ablation)")
    parser.add_argument("--hidden", type=int, default=runs.HIDDEN,
                        help=f"width of both hidden layers (the plan: {runs.HIDDEN}; another width is the size control "
                             "of the neighbourhood ablation)")
    _fusion_run.add_arguments(parser)
    args = parser.parse_args()
    if args.lambda_route < 0 or args.lambda_balance < 0 or not args.tau > 0 or not 0 <= args.balance_floor <= 1:
        print("STOP: --lambda-route and --lambda-balance must not be negative, --tau must be positive, "
              "--balance-floor must lie in 0..1")
        return 1
    if args.neighbourhood and (args.without or args.unit_temperatures):
        print("STOP: --neighbourhood adds inputs to the router as it is; it is one ablation, not to be combined with "
              "--without or --unit-temperatures")
        return 1
    if args.hidden < 1:
        print("STOP: --hidden must be at least 1")
        return 1
    if args.hidden != runs.HIDDEN and (args.neighbourhood or args.without or args.unit_temperatures):
        print("STOP: --hidden changes only the router's size, as the size control of the neighbourhood ablation; it is not "
              "to be combined with --neighbourhood, --without or --unit-temperatures")
        return 1
    if args.unit_temperatures and args.temperatures is not None:
        print("STOP: --temperatures has no use with --unit-temperatures, which takes T = 1 for both experts")
        return 1
    setup = _fusion_run.prepare(args, unit_temperatures=args.unit_temperatures)
    if setup is None:
        return 1
    columns = None if args.without is None else features.columns_without(args.without)
    inputs = (len(features.NAMES) if columns is None else len(columns)) + (models.CONTEXT_INPUTS if args.neighbourhood else 0)
    edges = list(training.range_edges())
    h_floor = args.balance_floor * math.log(len(dumps.EXPERTS))
    recipe = _fusion_run.base_recipe(
        args, setup, "router",
        model=f"MLP {inputs} -> {args.hidden} -> {args.hidden} -> 2, ReLU; weights = softmax of its output; "
              "last layer starts at zero; prediction = sum_k w_k softmax(logp_k / T_k)",
        loss="per scan, labelled points only: L_seg (cross-entropy weighted by -ln f_c of router_train, plus Lovasz-Softmax) "
             "+ lambda_route * mean KL(r || w), r_k proportional to q_k(y)^(1/tau), no gradient through r "
             "+ lambda_balance * sum over the range bins of max(0, h_floor - H(mean w in the bin))")
    recipe.update(lambda_route=args.lambda_route, tau=args.tau, lambda_balance=args.lambda_balance, h_floor=h_floor,
                  range_bin_edges_m=[edge for edge in edges if math.isfinite(edge)])
    if columns is not None:   # only for an ablation, so that the recipe of every other run stays as it was
        recipe.update(without=args.without, inputs=[features.NAMES[c] for c in columns])
    if args.unit_temperatures:
        recipe["unit_temperatures"] = True
    if args.hidden != runs.HIDDEN:   # only for the size control, so that the recipe of every other run stays as it was
        recipe["hidden"] = args.hidden
    run = args.run or runs.run_name(args.lambda_route, args.tau, args.seed, args.lambda_balance, args.balance_floor,
                                    without=args.without, unit_temperatures=args.unit_temperatures,
                                    neighbourhood=args.neighbourhood, hidden=args.hidden)

    def make_objective(class_weights: torch.Tensor):
        return training.router_objective(class_weights, lambda_route=args.lambda_route, tau=args.tau,
                                         lambda_balance=args.lambda_balance, h_floor=h_floor, bins=len(edges) - 1)

    title = (f"router, lambda_route {args.lambda_route:g}, tau {args.tau:g}, lambda_balance {args.lambda_balance:g}"
             + (f", without the {args.without} inputs ({inputs} inputs)" if columns is not None else "")
             + (", T = 1 for both experts" if args.unit_temperatures else "")
             + (f", with the {models.CONTEXT_INPUTS} neighbourhood inputs ({inputs} inputs)" if args.neighbourhood else "")
             + (f", width {args.hidden} in both hidden layers" if args.hidden != runs.HIDDEN else ""))
    options = {**({} if columns is None else {"columns": columns}),
               **({} if args.hidden == runs.HIDDEN else {"hidden": args.hidden})}
    return _fusion_run.execute(args, setup, run=run, method="router", title=title, recipe=recipe,
                               make_objective=make_objective, make_observer=Observer, show_extra=show_routing,
                               model_options=options or None)


if __name__ == "__main__":
    sys.exit(run_masked(main))
