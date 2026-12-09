"""The runs of the router grid, their names, and what several seeds say together (docs/PLAN.md §6, §7).

The grid of the plan is lambda_route in {0.1, 0.5, 1} times tau in {0.25, 1}, each
with seeds 0, 1 and 2: 18 runs. A finished run is kept in the checkpoint repo under
router/runs/<name>/ with its report.json (scripts/_fusion_run.py). This module names
the runs, pulls the numbers of the tables out of a report, and takes the mean and
the range (largest minus smallest) over the seeds, which is what the decision rule
of §6 compares. It also lists the runs of the RQ2 ablations (§10), each of which
changes one thing in the configuration fixed at Gate 2. Needs no torch.
"""
from __future__ import annotations

FOLDER = "router/runs"   # in the checkpoint repo and under results/
REPORT = "report.json"

LAMBDA_ROUTE = (0.1, 0.5, 1.0)
TAU = (0.25, 1.0)
SEEDS = (0, 1, 2)
LAMBDA_BALANCE, BALANCE_FLOOR = 0.1, 0.5   # the plan's defaults
STACKING = {"stacking": "baseline 6", "stacking_residual": "baseline 6b"}
LEARNED = {**STACKING, "amvnet": "baseline 7"}   # the learned baselines stored as runs under router/runs/<method>-seed<N>/
# the methods with fixed weights, stored by scripts/eval_fusion.py --store under router/fusion/<role>-<variant>/
FUSION_FOLDER = "router/fusion"
FUSION_VARIANTS = {"as-stored": "T = 1", "temperatures": "T_k"}
FIXED = {"spunet": "baseline 1, spunet alone", "cenet": "baseline 1, cenet alone",
         "mean_prob": "baseline 2, mean of probabilities", "mean_logprob": "baseline 3, mean of log-probabilities",
         "class_weights": "baseline 4, class-wise weights", "global_weights": "baseline 5, global weights"}
EXPECTED = {   # every baseline the second comparison of PLAN §6 looks at, and how it is recognised
    **{f"{FIXED[method]}{'' if method in ('spunet', 'cenet') else ', ' + FUSION_VARIANTS[variant]}": None
       for method in FIXED for variant in FUSION_VARIANTS
       if not (method in ("class_weights", "global_weights") and variant == "as-stored")},
    **{f"{method} ({label})": None for method, label in LEARNED.items()}}
LOSS_PARTS = ("loss", "cross_entropy", "lovasz", "route", "balance")   # in the epoch records of a run
# the RQ2 ablations (PLAN §10; choices agreed on 18 Nov, §16)
WITHOUT = ("geometry", "uncertainty")   # groups of router inputs that can be left out (router/features.py INPUT_GROUPS)
TAU_SWEEP = (0.1, 0.5, 2.0, 4.0)        # beside the grid's 0.25 and 1
# the RQ2 ablation "per-point vs neighbourhood" (PLAN §7; scope fixed on 9 Dec, §16): these three methods, each with
# the 76 neighbourhood inputs added, against their stored per-point runs
NEIGHBOURHOOD_SCRIPTS = {"router": "train_router.py", "stacking": "train_stacking.py", "amvnet": "train_amvnet.py"}
HIDDEN = 64   # the width of the router's two hidden layers (PLAN §7)
# the size control of that ablation (PLAN §16, 9 Dec): the per-point router at the width that gives it the number of
# parameters nearest to the neighbourhood router's 10,050: 13 -> 92 -> 92 -> 2, 10,030 parameters
SIZE_CONTROL_HIDDEN = 92


def run_name(lambda_route: float, tau: float, seed: int, lambda_balance: float = LAMBDA_BALANCE,
             balance_floor: float = BALANCE_FLOOR, without: str | None = None, unit_temperatures: bool = False,
             neighbourhood: bool = False, hidden: int = HIDDEN) -> str:
    """The name of a router run. lambda_balance and the floor appear only when they are not the plan's defaults;
    a group of inputs left out, T = 1, the neighbourhood inputs and another width only when an ablation asks for them."""
    if without is not None and without not in WITHOUT:
        raise ValueError(f"unknown group of inputs '{without}'; expected one of {WITHOUT}")
    if hidden < 1:
        raise ValueError(f"the hidden width must be at least 1, got {hidden}")
    return (f"router-lambda{lambda_route:g}-tau{tau:g}"
            + (f"-balance{lambda_balance:g}" if lambda_balance != LAMBDA_BALANCE else "")
            + (f"-floor{balance_floor:g}" if balance_floor != BALANCE_FLOOR else "")
            + (f"-without-{without}" if without else "")
            + ("-temperature1" if unit_temperatures else "")
            + ("-neighbourhood" if neighbourhood else "")
            + (f"-hidden{hidden}" if hidden != HIDDEN else "")
            + f"-seed{seed}")


def learned_name(method: str, seed: int, neighbourhood: bool = False) -> str:
    """The name of a run of a learned baseline (stacking, stacking_residual, amvnet)."""
    return f"{method}{'-neighbourhood' if neighbourhood else ''}-seed{seed}"


def neighbourhood_runs(lambda_route: float, tau: float, stacking: str, seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    """The runs of the ablation "per-point vs neighbourhood" around the choices of Gate 2, in the order they are
    trained: the three methods with the first seed, then the next seed.

    Each entry: "method" ("router", the stacking variant of Gate 2, "amvnet"), "label", "script" (a key of
    NEIGHBOURHOOD_SCRIPTS), "seed", "name", "arguments" (its command line, without the script) and "per_point"
    (the name of the stored run it is compared with: the same method and seed without the neighbourhood inputs).
    """
    if stacking not in STACKING:
        raise ValueError(f"unknown stacking variant '{stacking}'; expected one of {sorted(STACKING)}")
    out = []
    for seed in seeds:
        out.append({"method": "router", "label": f"router (lambda_route {lambda_route:g}, tau {tau:g})", "script": "router",
                    "seed": seed, "name": run_name(lambda_route, tau, seed, neighbourhood=True),
                    "arguments": ["--lambda-route", f"{lambda_route:g}", "--tau", f"{tau:g}", "--seed", str(seed),
                                  "--neighbourhood"],
                    "per_point": run_name(lambda_route, tau, seed)})
        out.append({"method": stacking, "label": f"{stacking} ({STACKING[stacking]})", "script": "stacking", "seed": seed,
                    "name": learned_name(stacking, seed, neighbourhood=True),
                    "arguments": ["--method", stacking, "--seed", str(seed), "--neighbourhood"],
                    "per_point": learned_name(stacking, seed)})
        out.append({"method": "amvnet", "label": f"amvnet ({LEARNED['amvnet']})", "script": "amvnet", "seed": seed,
                    "name": learned_name("amvnet", seed, neighbourhood=True),
                    "arguments": ["--seed", str(seed), "--neighbourhood"], "per_point": learned_name("amvnet", seed)})
    return out


def size_control_runs(lambda_route: float, tau: float, seeds: tuple[int, ...] = SEEDS,
                      hidden: int = SIZE_CONTROL_HIDDEN) -> list[dict]:
    """The runs of the size control of the neighbourhood ablation, one per seed: the per-point router of Gate 2 with
    both hidden layers `hidden` wide, so that it has about as many parameters as the neighbourhood router.

    Each entry has the keys of `neighbourhood_runs` ("per_point" is the stored run of width 64) and also
    "neighbourhood", the name of the neighbourhood router of the same seed.
    """
    return [{"method": "router", "label": f"router (lambda_route {lambda_route:g}, tau {tau:g}), width {hidden}",
             "script": "router", "seed": seed, "name": run_name(lambda_route, tau, seed, hidden=hidden),
             "arguments": ["--lambda-route", f"{lambda_route:g}", "--tau", f"{tau:g}", "--seed", str(seed),
                           "--hidden", str(hidden)],
             "per_point": run_name(lambda_route, tau, seed),
             "neighbourhood": run_name(lambda_route, tau, seed, neighbourhood=True)} for seed in seeds]


def report_path(name: str) -> str:
    """Where a run's report is in the checkpoint repo."""
    return f"{FOLDER}/{name}/{REPORT}"


def grid(seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    """Every run of the grid in the order it is trained: all six configurations with the first seed, then the next seed."""
    return [{"lambda_route": lambda_route, "tau": tau, "seed": seed, "name": run_name(lambda_route, tau, seed)}
            for seed in seeds for lambda_route in LAMBDA_ROUTE for tau in TAU]


def ablations(lambda_route: float, tau: float, seeds: tuple[int, ...] = SEEDS) -> list[dict]:
    """The runs of the RQ2 ablations around the configuration (lambda_route, tau), in the order they are trained:
    every ablation with the first seed, then the next seed.

    Each entry: "ablation" (what it changes), the settings of scripts/train_router.py ("lambda_route", "tau",
    "lambda_balance", "without", "unit_temperatures"), "seed", "name" (its run_name) and "arguments" (its
    command line, without the script).
    """
    changes = [("lambda_route 0 (no L_route)", {"lambda_route": 0.0}),
               ("lambda_balance 0 (no L_bal)", {"lambda_balance": 0.0}),
               ("without the geometry inputs", {"without": "geometry"}),
               ("without the uncertainty inputs", {"without": "uncertainty"}),
               ("T_k = 1", {"unit_temperatures": True}),
               *[(f"tau {value:g}", {"tau": value}) for value in TAU_SWEEP if value != tau]]
    out = []
    for seed in seeds:
        for label, change in changes:
            settings = {"lambda_route": lambda_route, "tau": tau, "lambda_balance": LAMBDA_BALANCE, "without": None,
                        "unit_temperatures": False, **change}
            arguments = ["--lambda-route", f"{settings['lambda_route']:g}", "--tau", f"{settings['tau']:g}", "--seed", str(seed)]
            if settings["lambda_balance"] != LAMBDA_BALANCE:
                arguments += ["--lambda-balance", f"{settings['lambda_balance']:g}"]
            if settings["without"]:
                arguments += ["--without", settings["without"]]
            if settings["unit_temperatures"]:
                arguments.append("--unit-temperatures")
            name = run_name(settings["lambda_route"], settings["tau"], seed, settings["lambda_balance"],
                            without=settings["without"], unit_temperatures=settings["unit_temperatures"])
            out.append({"ablation": label, **settings, "seed": seed, "name": name, "arguments": arguments})
    return out


def numbers(report: dict) -> dict[str, float | None]:
    """The numbers of one run's report that the tables show, under short keys. A value the report gives as n/a is None."""
    dev = report["dev"]
    out = {"miou": dev["miou"], "miou_seen": dev["miou_seen_classes"], "accuracy": dev["accuracy"], "far": dev["far"]["miou"],
           "ece": dev["ece"], "nll": dev["nll"], "brier": dev["brier"], "train_minutes": report["train_seconds"] / 60}
    out.update({f"iou/{name}": value for name, value in dev["iou"].items()})
    out.update({f"bin/{i}": b["miou"] for i, b in enumerate(dev["range_bins"])})
    history = report.get("history") or []   # one record per epoch: the mean loss per scan and its parts
    for key in LOSS_PARTS:
        if history and key in history[0]:
            out[f"first/{key}"], out[f"last/{key}"] = history[0][key], history[-1][key]
    if history and "balance" in history[0]:
        out["balance_max"] = max(record["balance"] for record in history)   # 0 if L_bal never acted
    routing = report.get("routing")   # only the router has it
    if routing:
        for expert in routing["experts"]:
            out[f"weight/{expert}"] = routing["mean_weight"][expert]
            out.update({f"weight_bin/{i}/{expert}": b["mean_weight"][expert] for i, b in enumerate(routing["range_bins"])})
        for outcome, row in routing["outcomes"].items():
            out[f"{outcome}/share"] = row["share_of_points"]
            out[f"{outcome}/fused_right"] = row["fused_right"]
            for expert in routing["experts"]:
                out[f"{outcome}/weight/{expert}"] = row["mean_weight"][expert]
                out[f"{outcome}/larger/{expert}"] = row["larger_weight_on"][expert]
    return out


def over_seeds(reports: dict[int, dict]) -> dict[str, dict]:
    """{key: {"values": {seed: value}, "mean", "range"}} over the seeds given.

    The range is the largest minus the smallest value (PLAN §6). The mean and the range of a key are None
    if any seed has no value for it (a class without a labelled point).
    """
    per_seed = {seed: numbers(report) for seed, report in sorted(reports.items())}
    out = {}
    for key in next(iter(per_seed.values()), {}):
        values = {seed: row.get(key) for seed, row in per_seed.items()}
        known = None not in values.values()
        out[key] = {"values": values,
                    "mean": sum(values.values()) / len(values) if known else None,
                    "range": max(values.values()) - min(values.values()) if known else None}
    return out


def decision(router: dict, baseline: dict) -> dict:
    """The rule of PLAN §6 on one metric: mean(router) - mean(baseline) > max(range(router), range(baseline)).

    Both arguments are one key's entry of `over_seeds`. A baseline without seeds has range 0.
    """
    difference = router["mean"] - baseline["mean"]
    largest = max(router["range"], baseline["range"])
    return {"difference": difference, "largest_range": largest, "holds": difference > largest}


def fusion_report_path(variant: str, role: str = "router_dev") -> str:
    """Where scripts/eval_fusion.py --store keeps the result of one variant in the checkpoint repo."""
    return f"{FUSION_FOLDER}/{role}-{variant}/{REPORT}"


def fixed_candidates(reports: dict[str, dict]) -> dict[str, dict]:
    """{label: {"miou": {"values", "mean", "range"}, "source": {"variant", "method"}}} of every baseline in the
    stored fusion results.

    `reports` maps a variant ("as-stored", "temperatures") to its report. The oracle and "either expert
    right" use the labels and are no baselines. A single expert has the same mIoU at any temperature, so it
    appears once. A baseline without seeds has range 0 (PLAN §6). "source" says where the result is stored.
    """
    out = {}
    for variant in FUSION_VARIANTS:
        if variant not in reports:
            continue
        for method, result in reports[variant]["methods"].items():
            if method not in FIXED:
                continue
            label = FIXED[method] + ("" if method in ("spunet", "cenet") else f", {FUSION_VARIANTS[variant]}")
            if label not in out:
                out[label] = {"miou": {"values": {variant: result["miou"]}, "mean": result["miou"], "range": 0.0},
                              "source": {"variant": variant, "method": method}}
    return out


def best(summaries: dict, seeds: tuple[int, ...] = SEEDS):
    """The key of the summary with the highest mean mIoU among those that have every seed; None if there is none."""
    complete = [key for key, summary in summaries.items() if set(summary["miou"]["values"]) == set(seeds)]
    return max(complete, key=lambda key: summaries[key]["miou"]["mean"]) if complete else None
