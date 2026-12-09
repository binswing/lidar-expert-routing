"""The single evaluation on final_eval (sequence 08) of every method (docs/PLAN.md §4 rule 6, §6, §9, §10).

    python scripts/final_eval.py            # scores every method once, stores the scores, then prints the result
    python scripts/final_eval.py --table    # prints the result again from the stored scores; scores nothing
    python scripts/final_eval.py --reliability   # prints only the data of the reliability diagrams (RQ4); the same

Needs, on disk: the scans and labels of final_eval (scripts/restore_data.py --roles final_eval) and both experts'
outputs for them, computed in the same session and never stored (PLAN §5.3):

    python scripts/dump_spunet.py --run spunet-v1 --roles final_eval
    python scripts/dump_cenet.py --run cenet-v1 --roles final_eval

Everything else comes from the private checkpoint repo: the choices of Gate 2 (router/gate2.json), the fitted files,
the stored runs of the learned methods, and the calibrators fitted on router_dev (scripts/fit_calibration.py).

1. Scoring, once (§4 rule 6). One pass over the scans computes, for each of the 20 methods of router/methods.py
   (baselines 1 to 7 and the router of Gate 2, every seed apart), its distribution for every labelled point, the
   way its router_dev scores were computed, and the three calibrated versions of it (router/calibration.py).
   eval/accumulate.py adds up every metric of §9 on the GPU: mIoU, per class, per range bin, the far subset, the 17
   seen classes, ECE, NLL and Brier (also per range bin), the confusion matrix of every scan for the block bootstrap,
   the oracle and "either expert right" (experts at T = 1), and what the router does with its weights (per range
   bin, by outcome, per class and range bin: RQ3). Then the cost (RQ6): parameters, and the time and the GPU memory
   that one scan takes from the experts' outputs to the fused distribution (batch 1, the median of 100 scans after
   10 warm-up scans). The scores are stored in the checkpoint repo (final_eval/scores.json and
   final_eval/frame_confusions.npz) before anything about them is printed; while scoring, only progress is printed.
   If scores are stored already, the script refuses: final_eval is scored once.
2. The result, from the stored scores (and with --table): both rules of §6 with the methods fixed at Gate 2 (the
   router against the stacking variant, and against the best baseline), the block bootstrap of both differences,
   gap closed, and the tables of RQ1, RQ3, RQ4 and RQ6. This part reads only the stored scores, so it can be printed
   again at any time without looking at final_eval again.

Exit code 0 when the result was printed; 1 when something is missing, does not fit together, or is scored already.
"""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from eval.accumulate import Accumulator  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from router import calibration, data, diagnostics, features, fusion, methods, models, neighbours, runs, training  # noqa: E402
from scripts import fit_calibration, gate2, hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

ROLE = "final_eval"
STORE = "final_eval"                       # folder in the checkpoint repo and under results/
SCORES, CONFUSIONS = f"{STORE}/scores.json", f"{STORE}/frame_confusions.npz"
COST_WARMUP, COST_FRAMES = 10, 100
BOOTSTRAP_SEED = 0
TOLERANCE = 1e-12
WEIGHTED = ("class_weights", "global_weights")


class Refused(Exception):
    """Something the evaluation needs is missing or does not belong to the methods fixed before it."""


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def pct(value: float | None, width: int = 7, digits: int = 2) -> str:
    return f"{'n/a':>{width}}" if value is None else f"{100 * value:{width}.{digits}f}"


def signed(value: float) -> str:
    return f"{100 * value:+.2f}"


# ---------------------------------------------------------------------------- what is compared

def chosen_keys(choices: dict, seeds: tuple[int, ...]) -> dict[str, list[str]]:
    """The method keys of the router, the stacking variant and the best baseline fixed at Gate 2."""
    router = choices["router"]
    source = choices["best_baseline"]["source"]
    if "learned" in source:
        best = [f"{source['learned']}-seed{s}" for s in seeds]
    elif source["method"] in dumps.EXPERTS or source["method"] in WEIGHTED:
        best = [source["method"]]
    else:
        best = [f"{source['method']}-{'T1' if source['variant'] == 'as-stored' else 'Tk'}"]
    return {"router": [runs.run_name(float(router["lambda_route"]), float(router["tau"]), s) for s in seeds],
            "stacking": [f"{choices['stacking']['method']}-seed{s}" for s in seeds], "best_baseline": best}


def families(every: list[methods.Method]) -> list[tuple[str, list[str]]]:
    """(label, keys) of every method, its seeds together, in the order of router/methods.py."""
    out: dict[str, list[str]] = {}
    for method in every:
        label = method.label.rsplit(", seed ", 1)[0] if method.seed is not None else method.label
        out.setdefault(label, []).append(method.key)
    return list(out.items())


# ---------------------------------------------------------------------------- 1. scoring

def load_calibrators(method: methods.Method, setup, run_report: dict | None, model_sha: str | None, listing: set[str],
                     folder: Path, device: str) -> dict:
    """The three calibrators fitted on router_dev for this method; refused unless they belong to it."""
    name = fit_calibration.stored_path(method.key)
    if name not in listing:
        raise Refused(f"{name} is not in the checkpoint repo: run scripts/fit_calibration.py first")
    record = json.loads(hf_store.download("checkpoints", name, folder).read_text(encoding="utf-8"))
    recipe = record["recipe"]
    expected = fit_calibration.recipe_of(method, setup, run_report, model_sha)
    keys = ["method", "expert_checkpoints", "calibration", "nll_eps"]
    keys += ["fusion", "variant", "temperatures", "weights_sha256"] if method.family == "fixed" else \
        ["run", "run_recipe_sha256", "model_sha256"]
    different = [key for key in keys if recipe.get(key) != expected.get(key)]
    if different or record.get("sample_only") is not False or record.get("role") != fit_calibration.DEV_ROLE:
        raise Refused(f"{name} was not fitted on router_dev for the method in use (different: {different})")
    return {kind: calibration.from_dict(record["calibrators"][kind]["parameters"], device) for kind in calibration.KINDS}, \
        record["recipe_sha256"]


def build(every: list[methods.Method], setup, listing: set[str], folder: Path, device: str):
    """Every method's predictor and calibrators, checked against what was fixed and fitted before final_eval."""
    predictors, calibrators, inputs = {}, {}, {}
    for method in every:
        run_report = model_sha = None
        if method.family == "fixed":
            predictors[method.key] = methods.fixed(method, setup.temperatures, setup.weights, device)
            inputs[method.key] = {"fusion": method.name, "variant": method.variant}
        else:
            names = {name: f"{runs.FOLDER}/{method.name}/{name}" for name in ("report.json", "model.pt")}
            if any(name not in listing for name in names.values()):
                raise Refused(f"{method.name} is not in the checkpoint repo")
            run_report = json.loads(hf_store.download("checkpoints", names["report.json"], folder).read_text(encoding="utf-8"))
            model_file = hf_store.download("checkpoints", names["model.pt"], folder)
            model_sha = methods.sha256(model_file)
            predictor, refusal = methods.learned(method, model_file, run_report, setup.temperatures, setup.stats,
                                                 setup.stats_sha256, setup.sources, device)
            if refusal:
                raise Refused(refusal)
            predictors[method.key] = predictor
            inputs[method.key] = {"run": method.name, "run_recipe_sha256": run_report["recipe_sha256"], "model_sha256": model_sha}
        calibrators[method.key], inputs[method.key]["calibration_sha256"] = load_calibrators(
            method, setup, run_report, model_sha, listing, folder, device)
    return predictors, calibrators, inputs


def frame_loader(args: argparse.Namespace, predictors: dict, scale: list[float]):
    """load(name): one scan with what can be done before the GPU, in the reading threads: the methods with fixed
    weights (numpy, float64, as scripts/eval_fusion.py), the oracle, and baseline 7's neighbours."""
    fixed = {key: p for key, p in predictors.items() if p.method.family == "fixed"}
    with_neighbours = any(p.needs_neighbours for p in predictors.values())

    def load(name: str) -> data.Frame:
        frame = data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name))
        keep = frame.target != metrics.IGNORE
        if with_neighbours:
            frame.neighbours = neighbours.of_frame(frame.xyz, frame.logps, scale)
        frame.fixed = {}
        for key, p in fixed.items():
            prob = methods.fixed_probabilities(p.method.name, frame.logps, p.scale, p.weights)[keep]
            with np.errstate(divide="ignore"):
                frame.fixed[key] = (prob, np.log(prob))
        as_stored = np.stack([fusion.probabilities(logp)[keep] for logp in frame.logps])
        target = frame.target[keep].astype(np.int64)
        frame.ceilings = {"oracle": metrics.oracle_prediction(as_stored, target),
                          "either_right": metrics.either_right_prediction(as_stored, target)}
        return frame

    return load


def score(args, frames: list[str], predictors: dict, calibrators: dict, device: str,
          select=None) -> tuple[dict, dict, dict]:
    """The pass over final_eval. Returns the scores of every method, the per-scan confusion matrices and the routing.

    `calibrators` maps each method to the calibrators to apply (none: {}). `select(frame)`, if given, is a boolean
    mask over the scan's points: only the labelled points it keeps are scored, while every method still reads the
    whole scan (RQ5 scores the full input on the points a sparser sensor would keep). Without it every labelled
    point is scored."""
    learned = [p for p in predictors.values() if p.model is not None]
    scale = learned[0].scale if learned else [1.0] * len(dumps.EXPERTS)
    if any(p.scale != scale for p in learned):
        raise Refused("the learned methods were trained at different temperatures")
    standardiser = learned[0].standardiser if learned else None
    edges = list(training.range_edges())
    bins, classes = len(edges) - 1, metrics.load_config()["num_classes"]
    keys = list(predictors)
    raw = {key: Accumulator(device, per_frame=True) for key in keys}
    calibrated = {(key, kind): Accumulator(device) for key in keys for kind in calibrators.get(key, {})}
    changed = {pair: torch.zeros((), dtype=torch.int64, device=device) for pair in calibrated}
    ceilings = {name: Accumulator(device, per_frame=name == "oracle") for name in ("oracle", "either_right")}
    routers = [key for key in keys if predictors[key].method.family == "router"]
    routing = {key: diagnostics.RoutingSummary(edges) for key in routers}
    class_bin = {key: [torch.zeros(classes * bins, dtype=torch.float64, device=device) for _ in range(2)] for key in routers}
    load = frame_loader(args, predictors, scale)
    started = time.time()
    for done, frame in enumerate(data.read_ahead(frames, load, workers=args.workers), start=1):
        keep = frame.target != metrics.IGNORE
        keep_t = torch.from_numpy(keep).to(device)
        target = torch.from_numpy(frame.target[keep].astype(np.int64)).to(device)
        xyz = torch.from_numpy(frame.xyz).to(device)
        range_bin = features.range_bin(xyz[keep_t], edges)
        range_m = torch.from_numpy(metrics.point_range(frame.xyz[keep])).to(device)
        density = features.log_density(xyz)[keep_t].to(torch.float64)
        points = training.labelled(training.points_of(frame, scale, standardiser, device)) if learned else None
        if points is not None and not torch.equal(points.target, target):
            raise Refused(f"{frame.name}: the learned methods' points are not the labelled points of the scan")
        if select is None:
            def pick(values):
                return values
        else:   # the scored points among the labelled ones; every method was computed on the whole scan
            sub = torch.from_numpy(np.asarray(select(frame), dtype=bool)[keep]).to(device)

            def pick(values):
                return values[sub]
            target, range_bin, range_m, density = pick(target), pick(range_bin), pick(range_m), pick(density)
        for key in keys:
            predictor = predictors[key]
            with torch.no_grad():
                if predictor.model is None:
                    prob, log_p = (pick(torch.from_numpy(a).to(device)) for a in frame.fixed[key])
                else:
                    log_p = pick(predictor.model.log_prob(points).to(torch.float64))
                    prob = torch.exp(log_p)
                raw[key].add(target, range_bin, prob=prob, group=frame.sequence)
                pred = prob.argmax(dim=1)
                for kind, model in calibrators.get(key, {}).items():
                    cal = torch.exp(calibration.apply(model, log_p, range_m, density))
                    calibrated[(key, kind)].add(target, range_bin, prob=cal)
                    changed[(key, kind)] += (cal.argmax(dim=1) != pred).sum()
                if key in routing:
                    weights = pick(torch.exp(predictor.model.log_weights(points.inputs)).to(torch.float64))
                    routing[key].add(weights, pick(points.log_q), pick(points.target), pick(points.range_bin), pred)
                    cell = target * bins + range_bin
                    class_bin[key][0] += torch.bincount(cell, minlength=classes * bins).to(torch.float64)
                    class_bin[key][1] += torch.bincount(cell, weights=weights[:, 0], minlength=classes * bins)
        for name, accumulator in ceilings.items():
            accumulator.add(target, range_bin, pred=pick(torch.from_numpy(frame.ceilings[name]).to(device)),
                            group=frame.sequence)
        if done % 200 == 0 or done == len(frames):
            print(f"  scoring {ROLE}: {done}/{len(frames)} scans, {(time.time() - started) / done:.3f} s per scan", flush=True)

    out = {}
    for key in keys:
        method = predictors[key].method
        cal = {}
        for kind in calibrators.get(key, {}):
            summary = calibrated[(key, kind)].evaluator().summary()
            cal[kind] = {name: summary[name] for name in ("ece", "nll", "brier", "reliability")}
            cal[kind]["by_bin"] = calibrated[(key, kind)].calibration_by_bin()
            cal[kind]["most_likely_class_changed"] = int(changed[(key, kind)])
        out[key] = {"label": method.label, "family": method.family, "seed": method.seed,
                    "scores": raw[key].evaluator().summary(), "calibration_by_bin": raw[key].calibration_by_bin(),
                    "calibrated": cal}
    confusions = {key: np.stack(raw[key].per_frame) for key in keys}
    confusions["oracle"] = np.stack(ceilings["oracle"].per_frame)
    groups = {tuple(raw[key].groups) for key in keys} | {tuple(ceilings["oracle"].groups)}
    if len(groups) != 1:
        raise Refused("the methods were not scored on the same scans in the same order")
    confusions["groups"] = np.array(next(iter(groups)))
    route = {}
    for key in routers:
        points_, weight = (part.reshape(classes, bins).cpu().numpy() for part in class_bin[key])
        route[key] = {**routing[key].result(), "per_class_range_bin": {
            "classes": metrics.load_config()["class_names"], "points": points_.astype(np.int64).tolist(),
            "mean_weight_first_expert": [[float(w / n) if n else None for w, n in zip(wr, nr)]
                                         for wr, nr in zip(weight, points_)]}}
    extra = {"ceilings": {name: acc.evaluator().summary() for name, acc in ceilings.items()}, "routing": route,
             "seconds_scoring": round(time.time() - started, 1)}
    return out, confusions, extra


def measure_cost(args, frames: list[str], predictors: dict, keys: list[str], device: str) -> dict:
    """RQ6 on this GPU: parameters, and per scan (batch 1) the time from the experts' outputs in memory to the fused
    distribution of every point on the device, and the GPU memory it takes at its peak; the median of COST_FRAMES
    scans after COST_WARMUP scans. Baseline 7 includes its neighbour search; the methods with fixed weights are
    computed in numpy, as everywhere in this project."""
    chosen = frames[:COST_WARMUP + COST_FRAMES]
    loaded = [data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name)) for name in chosen]
    out = {}
    for key in keys:
        predictor = predictors[key]
        times, peaks = [], []
        for frame in loaded:
            frame.neighbours = None
            if device == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            start = time.perf_counter()
            with torch.no_grad():
                if predictor.model is None:
                    prob = methods.fixed_probabilities(predictor.method.name, frame.logps, predictor.scale, predictor.weights)
                    torch.from_numpy(prob).to(device)
                else:
                    predictor.prepare(frame)
                    points = training.points_of(frame, predictor.scale, predictor.standardiser, device)
                    predictor.model.log_prob(points)
            if device == "cuda":
                torch.cuda.synchronize()
                peaks.append(torch.cuda.max_memory_allocated() - base)
            times.append(time.perf_counter() - start)
        timed = times[COST_WARMUP:]
        out[key] = {"label": predictor.method.label,
                    "parameters": 0 if predictor.model is None else models.parameter_count(predictor.model),
                    "seconds_median": statistics.median(timed), "seconds_mean": statistics.fmean(timed),
                    "scans_timed": len(timed), "warm_up_scans": min(COST_WARMUP, len(times)),
                    "peak_gpu_bytes": max(peaks[COST_WARMUP:]) if peaks[COST_WARMUP:] else None,
                    "points_per_scan_mean": statistics.fmean(len(f.xyz) for f in loaded[COST_WARMUP:]) if timed else None}
    experts = {}
    for path in sorted(results_dir("dumps").glob("*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("roles") == [ROLE] and report.get("seconds_per_frame"):
            experts[report.get("expert", path.stem)] = {"seconds_per_scan_mean": report["seconds_per_frame"],
                                                         "frames": report.get("frames_written_now"), "file": path.name}
    return {"device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu", "methods": out,
            "experts_from_their_output_scripts": experts,
            "note": ("the experts' times are the means their output scripts printed for this split, reading the scan "
                     "and writing the outputs included; not a median of 100 scans")}


# ---------------------------------------------------------------------------- 2. the result

def analyse(scores: dict, confusions: dict) -> tuple[dict, list[str]]:
    """Both rules, the bootstrap, gap closed and the tables, from the stored scores only."""
    lines: list[str] = []
    say = lines.append
    cfg = metrics.load_config()
    seeds = tuple(scores["seeds"])
    every = [methods.Method(**m) for m in scores["method_list"]]
    chosen = chosen_keys(scores["gate2"], seeds)
    results = scores["methods"]

    def summary(keys: list[str], get) -> dict:
        values = [get(results[k]["scores"]) for k in keys]
        if any(v is None for v in values):
            return {"values": values, "mean": None, "range": None}
        return {**metrics.seed_stats(values), "values": values}

    def miou(keys):
        return summary(keys, lambda s: s["miou"])

    primary = runs.decision(miou(chosen["router"]), miou(chosen["stacking"]))
    second = runs.decision(miou(chosen["router"]), miou(chosen["best_baseline"]))
    groups = confusions["groups"]
    settings = cfg["bootstrap"]
    bootstrap = {}
    for name, other, rule in (("router_minus_stacking", chosen["stacking"], primary),
                              ("router_minus_best_baseline", chosen["best_baseline"], second)):
        result = metrics.block_bootstrap_difference(np.stack([confusions[k] for k in chosen["router"]]),
                                                    np.stack([confusions[k] for k in other]), groups,
                                                    block_frames=settings["block_frames"], resamples=settings["resamples"],
                                                    seed=BOOTSTRAP_SEED)
        if abs(result["difference"] - rule["difference"]) > TOLERANCE:
            raise Refused(f"{name}: the bootstrap's difference on all scans is not the rule's")
        bootstrap[name] = result
    experts = {e: results[e]["scores"]["miou"] for e in dumps.EXPERTS}
    best_single = max(experts, key=experts.get)
    oracle = scores["ceilings"]["oracle"]["miou"]
    table = families(every)
    gap = {label: metrics.gap_closed(miou(keys)["mean"], experts[best_single], oracle) for label, keys in table}
    out = {"split": ROLE, "frames": scores["frames"], "points": scores["points"], "chosen": chosen,
           "primary_rule": primary, "second_comparison": second, "bootstrap": bootstrap,
           "gap_closed": {"best_single": best_single, "best_single_miou": experts[best_single], "oracle_miou": oracle,
                          "methods": gap},
           "families": {label: {"keys": keys, "miou": miou(keys)} for label, keys in table}}

    label_of = {key: label for label, keys in table for key in keys}
    width = 48
    say(f"\n=== final_eval (sequence 08, PLAN section 4 rule 6): {scores['frames']} scans, {scores['points']:,} scored points;"
        f" scored once on {scores['finished_utc']} ===")
    say("methods fixed at Gate 2 (router/gate2.json): router " + ", ".join(chosen["router"]) + "; stacking variant "
        + ", ".join(chosen["stacking"]) + "; best baseline " + ", ".join(chosen["best_baseline"]))
    say("\nRQ1: mIoU over the 19 classes (%), every seed, the mean and the range")
    for title, keys in (("router", chosen["router"]), ("stacking variant", chosen["stacking"]),
                        ("best baseline", chosen["best_baseline"])):
        m = miou(keys)
        say(f"  {title:<18} {label_of[keys[0]]:<{width}} " + " ".join(pct(v) for v in m["values"])
            + f" | mean {pct(m['mean'])} range {pct(m['range'])}")
    for title, rule in (("primary rule, router - stacking", primary), ("second comparison, router - best baseline", second)):
        say(f"{title}: {signed(rule['difference'])} points; the larger of the two ranges {pct(rule['largest_range'], 0)}; "
            + ("HOLDS" if rule["holds"] else "does NOT hold"))
    first = bootstrap["router_minus_stacking"]
    say(f"block bootstrap (section 9; secondary, the rules decide): {first['resamples']} resamples of {first['blocks']} blocks "
        f"of consecutive scans, seed {first['seed']}; the mean over a method's seeds in every resample")
    for name, title in (("router_minus_stacking", "router - stacking"), ("router_minus_best_baseline", "router - best baseline")):
        b = bootstrap[name]
        say(f"  {title}: {signed(b['difference'])} points, 95% interval [{signed(b['ci95'][0])}, {signed(b['ci95'][1])}]; "
            f"the router ahead in {100 * b['share_above_zero']:.1f}% of the resamples")

    say(f"\nevery method (%; seeded methods: mean over the seeds, range in brackets); gap closed = (mIoU - best single "
        f"expert {best_single} {pct(experts[best_single], 0)}) / (oracle {pct(oracle, 0)} - it), oracle at T = 1")
    say(f"  {'':<{width}} {'mIoU':>16} {'mIoU-17':>8} {'30 m+':>7} {'acc':>7} {'gap':>7}")
    for label, keys in table:
        m = miou(keys)
        rest = [summary(keys, get)["mean"] for get in (lambda s: s["miou_seen_classes"], lambda s: s["far"]["miou"],
                                                       lambda s: s["accuracy"])]
        spread = f"({pct(m['range'], 0)})" if len(keys) > 1 else ""
        say(f"  {label:<{width}} {pct(m['mean'])} {spread:>8} " + " ".join(pct(v) for v in rest) + f" {gap[label]:7.3f}")
    ceil = scores["ceilings"]
    say(f"  ceilings, which use the labels: oracle {pct(ceil['oracle']['miou'], 0)}, either expert right "
        f"{pct(ceil['either_right']['miou'], 0)}")

    shown = [(label, keys) for label, keys in table]
    def short_name(label: str) -> str:
        if label.startswith("baseline 1, "):
            return label.split(", ")[1].split()[0]                       # spunet, cenet
        name = label.replace("baseline ", "b").split(",")[0]
        return name + (" T=1" if label.endswith("T = 1") else " T_k" if label.endswith("T_k") else "")

    short = {label: short_name(label) for label, keys in shown}
    say("\nRQ3: mIoU per range bin (%), mean over the seeds; columns: " + ", ".join(f"{short[l]} = {l}" for l, _ in shown))
    say(f"  {'':<14}" + "".join(f"{short[l][:9]:>10}" for l, _ in shown))
    for i, b in enumerate(results[shown[0][1][0]]["scores"]["range_bins"]):
        name = f"{b['from_m']:g}+ m" if b["to_m"] is None else f"{b['from_m']:g}-{b['to_m']:g} m"
        say(f"  {name:<14}" + "".join(pct(summary(keys, lambda s, i=i: s["range_bins"][i]["miou"])["mean"], 10)
                                      for _, keys in shown))
    say("IoU per class (%), mean over the seeds")
    for name in cfg["class_names"]:
        say(f"  {name:<14}" + "".join(pct(summary(keys, lambda s, n=name: s["iou"][n])["mean"], 10) for _, keys in shown))

    routers = [k for k in chosen["router"] if k in scores["routing"]]
    if routers:
        experts_ = scores["routing"][routers[0]]["experts"]
        say(f"\nRQ3: the router's mean weight on {experts_[0]}, mean over the seeds")
        bins_ = scores["routing"][routers[0]]["range_bins"]
        say(f"  all points {np.mean([scores['routing'][k]['mean_weight'][experts_[0]] for k in routers]):.3f}; per range bin: "
            + ", ".join(f"{b['from_m']:g}{'+' if b['to_m'] is None else '-' + format(b['to_m'], 'g')} m "
                        f"{np.mean([scores['routing'][k]['range_bins'][i]['mean_weight'][experts_[0]] for k in routers]):.3f}"
                        for i, b in enumerate(bins_)))
        for outcome in scores["routing"][routers[0]]["outcomes"]:
            rows = [scores["routing"][k]["outcomes"][outcome] for k in routers]
            say(f"  {outcome}: {100 * np.mean([r['share_of_points'] for r in rows]):.1f}% of the points; larger weight on "
                + ", ".join(f"{e} {100 * np.mean([r['larger_weight_on'][e] for r in rows]):.1f}%" for e in experts_)
                + f"; fused prediction right {100 * np.mean([r['fused_right'] for r in rows]):.1f}%")
        say(f"  per class and range bin (weight on {experts_[0]}, mean over the seeds; '-' = no point):")
        say(f"  {'':<14}" + "".join(f"{(str(b['from_m']) + '+' if b['to_m'] is None else str(b['from_m']) + '-' + str(b['to_m'])):>9}"
                                    for b in bins_))
        stacked = np.array([scores["routing"][k]["per_class_range_bin"]["mean_weight_first_expert"] for k in routers],
                           dtype=float)                                # None (no point) becomes NaN
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # a cell without a point in any seed stays NaN
            cells = np.nanmean(stacked, axis=0)
        for c, name in enumerate(cfg["class_names"]):
            say(f"  {name:<14}" + "".join(f"{'-':>9}" if np.isnan(v) else f"{v:9.3f}" for v in cells[c]))

    say("\nRQ4: calibration (ECE in %, NLL, Brier), mean over the seeds: as the method is, then after the global "
        "temperature, DeptS and the calibration head (all fitted on router_dev)")
    say(f"  {'':<{width}} {'ECE':>28} | {'NLL':>32} | {'Brier':>32}")
    for label, keys in table:
        row = []
        for metric_name in ("ece", "nll", "brier"):
            values = [np.mean([results[k]["scores"][metric_name] for k in keys])]
            values += [np.mean([results[k]["calibrated"][kind][metric_name] for k in keys]) for kind in calibration.KINDS]
            row.append(" ".join(f"{100 * v:6.2f}" if metric_name == "ece" else f"{v:7.4f}" for v in values))
        say(f"  {label:<{width}} " + " | ".join(row))
    say("ECE (%) per range bin: as the method is / global / DeptS / head, mean over the seeds")
    for label, keys in table:
        if label_of[chosen["router"][0]] != label and label_of[chosen["best_baseline"][0]] != label \
                and label_of[chosen["stacking"][0]] != label:
            continue
        cells = []
        for i, b in enumerate(results[keys[0]]["calibration_by_bin"]):
            parts = [np.mean([results[k]["calibration_by_bin"][i]["ece"] for k in keys])]
            parts += [np.mean([results[k]["calibrated"][kind]["by_bin"][i]["ece"] for k in keys]) for kind in calibration.KINDS]
            name = f"{b['from_m']:g}+" if b["to_m"] is None else f"{b['from_m']:g}-{b['to_m']:g}"
            cells.append(f"{name} m " + "/".join(f"{100 * v:.2f}" for v in parts))
        say(f"  {label}: " + "; ".join(cells))
    moved = {f"{k} {kind}": results[k]["calibrated"][kind]["most_likely_class_changed"] for k in results
             for kind in calibration.KINDS if results[k]["calibrated"][kind]["most_likely_class_changed"]}
    say("most likely class: kept at every point by every calibrator" if not moved else
        "most likely class CHANGED by a calibrator at some points: " + ", ".join(f"{k} {n}" for k, n in moved.items()))

    cost = scores.get("cost")
    if cost:
        say(f"\nRQ6: cost on {cost['device']}, per scan, batch 1, from the experts' outputs in memory to the fused "
            f"distribution of every point (median of {COST_FRAMES} scans after {COST_WARMUP})")
        for key, c in cost["methods"].items():
            peak = "n/a" if c["peak_gpu_bytes"] is None else f"{c['peak_gpu_bytes'] / 2**20:.0f} MiB"
            say(f"  {c['label']:<{width}} {c['parameters']:>7,} parameters; {1000 * c['seconds_median']:7.1f} ms "
                f"(mean {1000 * c['seconds_mean']:.1f}); peak GPU memory {peak}")
        for expert, e in cost["experts_from_their_output_scripts"].items():
            say(f"  expert {expert}: {1000 * e['seconds_per_scan_mean']:.0f} ms per scan (the mean its output script "
                "printed, reading and writing included)")
    return out, lines


def reliability_lines(scores: dict) -> list[str]:
    """The data of the reliability diagrams (RQ4), from the stored scores: for every method (its seeds pooled) as it
    is and after each calibrator, per confidence bin, the number of points, their mean confidence and their accuracy.
    Pooling weights each seed's bin by its points, so a pooled bin is the bin of all the seeds' points together."""
    every = [methods.Method(**m) for m in scores["method_list"]]
    bins = metrics.load_config()["ece_bins"]
    lines = [f"\n=== reliability on {ROLE} (PLAN section 9, RQ4): {bins} equal-width confidence bins, bin b holding the "
             f"confidences in (b/{bins}, (b+1)/{bins}]; a method's seeds pooled, each bin weighted by its points ===",
             "method | variant | points per bin | mean confidence per bin | accuracy per bin ('-': no point)"]
    variants = {"as is": None, **{calibration.LABELS[kind]: kind for kind in calibration.KINDS}}
    for label, keys in families(every):
        for variant, kind in variants.items():
            entries = [scores["methods"][k]["scores"]["reliability"] if kind is None else
                       scores["methods"][k]["calibrated"][kind]["reliability"] for k in keys]
            points = [sum(e["bin_points"][b] for e in entries) for b in range(bins)]

            def pooled(field: str) -> list[str]:
                out = []
                for b in range(bins):
                    total = sum(e["bin_points"][b] * e[field][b] for e in entries if e["bin_points"][b])
                    out.append(f"{total / points[b]:.4f}" if points[b] else "-")
                return out

            lines.append(f"{label} | {variant} | " + " ".join(map(str, points)) + " | "
                         + " ".join(pooled("bin_confidence")) + " | " + " ".join(pooled("bin_accuracy")))
    return lines


# ---------------------------------------------------------------------------- the script

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true", help="print the result from the stored scores; score nothing")
    parser.add_argument("--reliability", action="store_true",
                        help="print only the data of the reliability diagrams, from the stored scores; score nothing")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(runs.SEEDS))
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--temperatures", type=Path, metavar="FILE", help="default: results/router/temperatures.json")
    parser.add_argument("--feature-stats", type=Path, metavar="FILE", help="default: results/router/feature_stats.json")
    parser.add_argument("--weights", type=Path, metavar="FILE", help="default: results/router/weights.json")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()
    args.table = args.table or args.reliability

    found = hf_store.check("checkpoints", write=not args.table)
    print(f"checkpoint repo: {found['repo']} (private{'' if args.table else ', writable'})", flush=True)
    listing = set(hf_store.listing("checkpoints"))
    folder = results_dir(STORE)
    if args.table or SCORES in listing:
        if SCORES not in listing:
            print(f"STOP: final_eval is not scored yet ({SCORES} is not in the checkpoint repo)")
            return 1
        scores = json.loads(hf_store.download("checkpoints", SCORES, folder / "_repo").read_text(encoding="utf-8"))
        if not args.table:
            print(f"STOP: final_eval was scored once already ({scores['finished_utc']}); it is never scored again "
                  "(PLAN section 4 rule 6). --table prints the stored result.")
            return 1
        if args.reliability:
            print("\n".join(reliability_lines(scores)))
            return 0
        with np.load(hf_store.download("checkpoints", CONFUSIONS, folder / "_repo")) as stored:
            confusions = {name: stored[name] for name in stored.files}
        result, lines = analyse(scores, confusions)
        write_json(folder / "result.json", result)
        print("\n".join(lines))
        return 0

    if gate2.STORED not in listing:
        print(f"STOP: the checkpoint repo holds no Gate 2 result ({gate2.STORED}), which fixes the methods compared here")
        return 1
    gate = json.loads(hf_store.download("checkpoints", gate2.STORED, folder / "_repo").read_text(encoding="utf-8"))
    seeds = tuple(args.seeds)
    frames = list(splits.frames(ROLE))
    needed = [(expert, extra) for expert in dumps.EXPERTS for extra in (None, *dumps.EXTRAS[expert])]
    missing = [f for f in frames if not all(dumps.frame_path(args.dumps, e, *splits.parse_frame_id(f), extra=x).exists()
                                            for e, x in needed)]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} scans of {ROLE} lack an expert output under {args.dumps}, e.g. "
              f"{missing[0]}. Compute them first: scripts/dump_spunet.py --run spunet-v1 --roles {ROLE} and "
              f"scripts/dump_cenet.py --run cenet-v1 --roles {ROLE}.")
        return 1
    setup = fit_calibration.prepare(args, ROLE)
    if setup is None:
        return 1
    if setup.sample:
        print("STOP: final_eval is scored on all its scans or not at all")
        return 1
    router = gate["choices"]["router"]
    every = methods.every_method(float(router["lambda_route"]), float(router["tau"]), seeds)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"final_eval: {len(frames)} scans, {len(every)} methods with 3 calibrators each, on {device}; started {now()}. "
          "Only progress is printed until the scores are stored.", flush=True)
    try:
        predictors, calibrators, inputs = build(every, setup, listing, folder / "_repo", device)
        results, confusions, extra = score(args, frames, predictors, calibrators, device)
    except Refused as error:
        print(f"STOP: {error}")
        return 1
    print(f"scored in {extra['seconds_scoring'] / 60:.1f} min; measuring the cost (RQ6)", flush=True)
    chosen = chosen_keys(gate["choices"], seeds)
    cost_keys = [chosen["router"][0], *(f"{family}-seed{seeds[0]}" for family in runs.LEARNED), chosen["best_baseline"][0]]
    cost = measure_cost(args, frames, predictors, list(dict.fromkeys(k for k in cost_keys if k in predictors)), device)
    first = next(iter(results.values()))["scores"]
    scores = {"split": ROLE, "frames": len(frames), "points": first["points"], "seeds": list(seeds),
              "gate2": {name: gate["choices"][name] for name in ("router", "stacking", "best_baseline")},
              "method_list": [dict(vars(m)) for m in every], "sources": setup.sources, "temperatures": setup.temperatures,
              "inputs": inputs, "methods": results, **extra, "cost": cost, "finished_utc": now()}
    path, matrices = folder / "scores.json", folder / "frame_confusions.npz"
    write_json(path, scores)
    np.savez_compressed(matrices, **confusions)
    hf_store.upload("checkpoints", {SCORES: path, CONFUSIONS: matrices})
    print(f"=== final_eval: the scores are stored in the checkpoint repo under {STORE}/ ({now()}) ===", flush=True)
    try:
        result, lines = analyse(scores, confusions)
    except Refused as error:
        print(f"STOP: {error}")
        return 1
    write_json(folder / "result.json", result)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
