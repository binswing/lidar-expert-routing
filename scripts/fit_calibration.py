"""Fit the calibrators for every method on router_dev and store them (docs/PLAN.md §7, §8 baseline 8, §9, §10 RQ4).

    python scripts/fit_calibration.py            # fits the methods that are not stored yet, then prints the tables
    python scripts/fit_calibration.py --table    # only the tables of the stored fits; trains nothing, needs no data

The methods are the 20 of router/methods.py: baselines 1 to 7 and the router fixed at
Gate 2 (read from router/gate2.json in the checkpoint repo), each seed apart. For each
method, one pass over the scans of router_dev computes its log-probabilities for every
labelled point, in float64. Its mIoU from this pass must be the one of its stored
scores (scripts/eval_fusion.py --store, or the run's report.json), so that the
calibrators are fitted to exactly the method that was scored. Then the three
calibrators of router/calibration.py are fitted on those points by NLL: a global
temperature (baseline 8), DeptS (baseline 8) and the calibration head (PLAN §7). It is
checked that none of them changes a point's most likely class, and the result is
stored as router/calibration/<method>.json in the checkpoint repo (and under
results/router/calibration/).

Nothing is compared here. The calibrators are fitted on router_dev, so the methods
are compared before and after calibration on final_eval only (PLAN §9). The tables
show what each fit did on the points it was fitted on (the NLL at the start and after
the fit, in-sample), its parameters, the spread of its temperatures, and whether it
settled before its cap of iterations.

A method stored with the same recipe is not fitted again; one stored with another
recipe is refused unless --force is given. Meant as a background job
(scripts/molab/job.py): each method is stored when it is done, so the job can be started
again at any time and carries on. With --frames-per-role the split is sampled: a test
of the pipeline, never uploaded, and the mIoU is not checked against the stored scores.

Needs the scans, labels and both experts' outputs of router_dev on disk; the fitted
files and the stored runs are fetched from the checkpoint repo. Uses the GPU if there
is one. Exit code 0 when every chosen method is fitted (--table: when Gate 2 is stored).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import dumps, splits  # noqa: E402
from router import calibration, data, features, files, methods, runs  # noqa: E402
from scripts import _fusion_run, ablations, hf_store  # noqa: E402
from scripts._common import results_dir, run_masked, write_json  # noqa: E402

DEV_ROLE = "router_dev"
FOLDER = "router/calibration"   # in the checkpoint repo and under results/
WEIGHTED = ("class_weights", "global_weights")
MIOU_TOLERANCE = 1e-9           # the mIoU of this pass and the stored one; one changed point moves it by about 1e-6
C = 19


def stored_path(key: str) -> str:
    return f"{FOLDER}/{key}.json"


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


@dataclass
class Setup:
    frames: list[str]
    sample: bool
    sources: dict
    temperatures: dict
    stats: dict
    stats_sha256: str
    weights: dict
    weights_sha256: str


def prepare(args: argparse.Namespace, role: str = DEV_ROLE) -> Setup | None:
    """The frames of `role` and the fitted files, checked. Prints the reason and returns None on a refusal.

    The fitted files must belong to the expert checkpoints whose outputs are on disk (router/files.py).
    """
    frames = dumps.sample_frames(role, getattr(args, "frames_per_role", None))
    splits.check_not_expert(frames)
    sample = len(frames) < len(splits.frames(role))
    needed = [(expert, extra) for expert in dumps.EXPERTS for extra in (None, *dumps.EXTRAS[expert])]
    missing = [f for f in frames if not all(
        dumps.frame_path(args.dumps, expert, *splits.parse_frame_id(f), extra=extra).exists() for expert, extra in needed)]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} frames of {role} lack an expert output under {args.dumps}, "
              f"e.g. {missing[0]}. Get them first (scripts/restore_dumps.py --experts {' '.join(dumps.EXPERTS)} "
              f"--roles {role}).")
        return None
    sources = files.expert_sources(args.dumps)
    paths = {"temperatures": _fusion_run.fitted_file(args.temperatures, files.TEMPERATURES),
             "stats": _fusion_run.fitted_file(args.feature_stats, files.FEATURE_STATS),
             "weights": _fusion_run.fitted_file(args.weights, files.WEIGHTS)}
    temperatures, refusal = files.read_temperatures(paths["temperatures"], sources)
    stats = weights = None
    if refusal is None:
        stats, refusal = files.read_feature_stats(paths["stats"], sources, temperatures, features.NAMES)
    if refusal is None:
        weights, refusal = files.read_weights(paths["weights"], sources, temperatures)
    if refusal is None and not sample:
        for path in paths.values():
            if json.loads(path.read_text(encoding="utf-8")).get("sample_only"):
                refusal = f"{path} was fitted on a sample; a real fit needs the real file"
    if refusal:
        print("STOP: " + refusal)
        return None
    return Setup(frames, sample, sources, temperatures, stats, methods.sha256(paths["stats"]), weights,
                 methods.sha256(paths["weights"]))


def recipe_of(method: methods.Method, setup: Setup, run_report: dict | None, model_sha256: str | None) -> dict:
    """What decides a method's fitted calibrators."""
    recipe = {"method": method.key, "role": DEV_ROLE, "frames": len(setup.frames),
              "expert_checkpoints": {e: setup.sources[e].get("checkpoint_sha256") for e in dumps.EXPERTS},
              "calibration": calibration.settings(), "nll_eps": metrics.load_config()["nll_eps"]}
    if method.family == "fixed":
        scale = ({e: 1.0 for e in dumps.EXPERTS} if method.variant == "as-stored" else dict(setup.temperatures))
        recipe.update(fusion=method.name, variant=method.variant, temperatures=scale,
                      weights_sha256=setup.weights_sha256 if method.name in WEIGHTED else None)
    else:
        recipe.update(run=method.name, run_recipe_sha256=run_report["recipe_sha256"], model_sha256=model_sha256)
    return recipe


def stored_scores(method: methods.Method, setup: Setup, listing: set[str], folder: Path,
                  run_report: dict | None) -> tuple[dict | None, str | None]:
    """({"miou", "nll"} of the method's stored scores on router_dev, None), or (None, why they cannot be used)."""
    if method.family != "fixed":
        return {"miou": run_report["dev"]["miou"], "nll": run_report["dev"]["nll"]}, None
    name = runs.fusion_report_path(method.variant, DEV_ROLE)
    if name not in listing:
        return None, f"{name} is not in the checkpoint repo: run scripts/eval_fusion.py --store first"
    report = json.loads(hf_store.download("checkpoints", name, folder).read_text(encoding="utf-8"))
    recipe, scale = report["recipe"], recipe_of(method, setup, None, None)["temperatures"]
    if report.get("sample_only") is not False or report.get("frames") != len(setup.frames):
        return None, f"{name} is not a result on all {len(setup.frames)} scans of {DEV_ROLE}"
    if recipe["temperatures"] != scale:
        return None, f"{name} was computed at the temperatures {recipe['temperatures']}, this method uses {scale}"
    if recipe["expert_checkpoints"] != {e: setup.sources[e].get("checkpoint_sha256") for e in dumps.EXPERTS}:
        return None, f"{name} was computed from the outputs of other expert checkpoints"
    if method.name in WEIGHTED and recipe.get("weights_sha256") != setup.weights_sha256:
        return None, f"{name} was computed with other weights of baselines 4 and 5 than the file in use"
    scores = report["methods"].get(method.name)
    if scores is None:
        return None, f"{name} holds no result of {method.name}"
    return {"miou": scores["miou"], "nll": scores["nll"]}, None


def outputs(predictor: methods.Predictor, frames: list[str], args: argparse.Namespace, device: str) -> dict:
    """The method's log-probabilities and the calibrators' inputs for every labelled point of the frames, on the device."""
    parts = {"log_p": [], "target": [], "range_m": [], "density": []}

    def load(name: str) -> data.Frame:
        return predictor.prepare(data.load_frame(args.dumps, args.data_root, *splits.parse_frame_id(name)))

    started = time.time()
    for done, frame in enumerate(data.read_ahead(frames, load, workers=args.workers), start=1):
        keep = frame.target != metrics.IGNORE
        parts["log_p"].append(predictor.log_prob(frame))
        parts["target"].append(torch.from_numpy(frame.target[keep].astype(np.int64)).to(device))
        parts["range_m"].append(torch.from_numpy(metrics.point_range(frame.xyz[keep])).to(device))
        density = features.log_density(torch.from_numpy(frame.xyz).to(device))
        parts["density"].append(density[torch.from_numpy(keep).to(device)].to(torch.float64))
        if done % 200 == 0 or done == len(frames):
            print(f"  outputs on {DEV_ROLE}: {done}/{len(frames)} frames, {(time.time() - started) / done:.3f} s per frame",
                  flush=True)
    out = {key: torch.cat(value) for key, value in parts.items()}
    parts.clear()
    return out


def fit_method(method: methods.Method, predictor: methods.Predictor, setup: Setup, recipe: dict, scores: dict | None,
               args: argparse.Namespace, device: str) -> dict | None:
    """One pass over the frames, the check against the stored scores, the three fits. None (and why) on a refusal."""
    started = time.time()
    points = outputs(predictor, setup.frames, args, device)
    log_p, target, range_m, density = points["log_p"], points["target"], points["range_m"], points["density"]
    pred = log_p.argmax(dim=1)
    confusion = torch.bincount(target * C + pred, minlength=C * C).reshape(C, C).cpu().numpy()
    eps = metrics.load_config()["nll_eps"]
    check = {"miou": metrics.miou(confusion), "nll": calibration.mean_nll(None, log_p, target, range_m, density, eps),
             "stored_miou": None if scores is None else scores["miou"],
             "stored_nll": None if scores is None else scores["nll"]}
    outputs_seconds = time.time() - started
    if scores is None:
        print(f"  mIoU {100 * check['miou']:.4f}%, NLL {check['nll']:.4f} (a sample: not checked against stored scores)")
    else:
        difference = check["miou"] - scores["miou"]
        print(f"  mIoU {100 * check['miou']:.4f}% (stored: {100 * scores['miou']:.4f}%, difference {difference:.1e}); "
              f"NLL {check['nll']:.4f} (stored: {scores['nll']:.4f})", flush=True)
        if abs(difference) > MIOU_TOLERANCE:
            print(f"STOP: {method.key}: this pass does not reproduce the stored mIoU, so the calibrators would be fitted "
                  "to another output than the one that was scored. Nothing was stored for this method.")
            return None
    fitted, started = {}, time.time()
    for kind in calibration.KINDS:
        result = calibration.fit(kind, log_p, target, range_m, density, eps, log=print)
        model = result.pop("model")
        changed = 0
        with torch.no_grad():
            for i in range(0, len(target), calibration.CHUNK):
                part = slice(i, i + calibration.CHUNK)
                calibrated = calibration.apply(model, log_p[part], range_m[part], density[part])
                changed += int((calibrated.argmax(dim=1) != pred[part]).sum())
        result["most_likely_class_changed"] = changed
        fitted[kind] = result
        print(f"  {calibration.LABELS[kind]}: NLL {result['nll_start']:.4f} at the start, {result['nll_fitted']:.4f} "
              f"fitted (in-sample); {result['iterations']} iterations, "
              + (f"REACHED THE CAP of {result['max_iterations']}" if result["reached_cap"] else
                 f"stopped by {result['stopped']}") + f", {result['seconds']:.0f} s; "
              f"temperatures {result['temperatures']['smallest']:.3f} to {result['temperatures']['largest']:.3f}; "
              f"most likely class changed at {changed} points", flush=True)
    del points, log_p, target, range_m, density, pred
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"method": method.key, "label": method.label, "role": DEV_ROLE, "frames": len(setup.frames),
            "points": int(confusion.sum()), "sample_only": setup.sample, "recipe": recipe,
            "recipe_sha256": hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest(),
            "check": check, "calibrators": fitted,
            "seconds": {"outputs": round(outputs_seconds, 1), "fits": round(time.time() - started, 1)},
            "device": device, "finished_utc": now()}


def run(args: argparse.Namespace, chosen: list[methods.Method], listing: set[str], folder: Path) -> tuple[dict, bool]:
    """Fit what is missing. Returns the records of this call and of the stored fits, and whether nothing was refused."""
    setup = prepare(args)
    if setup is None:
        return {}, False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    upload = not (args.no_upload or setup.sample)
    records, clean = {}, True
    print(f"calibrators for {len(chosen)} methods on {DEV_ROLE}: {len(setup.frames)} frames, on {device}"
          + (" (A SAMPLE of the split: a test, not a result; nothing is uploaded)" if setup.sample else ""), flush=True)
    for index, method in enumerate(chosen, start=1):
        print(f"\n=== calibration: {index} of {len(chosen)}, {method.key} ({method.label}), started {now()} ===", flush=True)
        run_report = model_file = model_sha = None
        if method.family != "fixed":
            names = {name: f"{runs.FOLDER}/{method.name}/{name}" for name in ("report.json", "model.pt")}
            if any(name not in listing for name in names.values()):
                print(f"STOP: {method.name} is not in the checkpoint repo; train it first")
                clean = False
                continue
            run_report = json.loads(hf_store.download("checkpoints", names["report.json"], folder / "_repo")
                                    .read_text(encoding="utf-8"))
            model_file = hf_store.download("checkpoints", names["model.pt"], folder / "_repo")
            model_sha = methods.sha256(model_file)
        recipe = recipe_of(method, setup, run_report, model_sha)
        recipe_sha = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
        if upload and stored_path(method.key) in listing:
            stored = json.loads(hf_store.download("checkpoints", stored_path(method.key), folder / "_repo")
                                .read_text(encoding="utf-8"))
            if stored["recipe_sha256"] == recipe_sha:
                print(f"=== {method.key} is already in the checkpoint repo (fitted {stored['finished_utc']}); "
                      "nothing was fitted ===", flush=True)
                records[method.key] = stored
                continue
            if not args.force:
                changed = sorted(key for key in recipe if stored["recipe"].get(key) != recipe[key])
                print(f"STOP: the checkpoint repo holds {stored_path(method.key)} with another recipe (different: "
                      f"{changed}). Give --force to replace it.")
                clean = False
                continue
        if method.family == "fixed":
            predictor = methods.fixed(method, setup.temperatures, setup.weights, device)
        else:
            predictor, refusal = methods.learned(method, model_file, run_report, setup.temperatures, setup.stats,
                                                 setup.stats_sha256, setup.sources, device)
            if refusal:
                print("STOP: " + refusal)
                clean = False
                continue
        scores = None
        if not setup.sample:
            scores, refusal = stored_scores(method, setup, listing, folder / "_repo", run_report)
            if refusal:
                print("STOP: " + refusal)
                clean = False
                continue
        record = fit_method(method, predictor, setup, recipe, scores, args, device)
        if record is None:
            clean = False
            continue
        path = folder / f"{method.key}{'_sample' if setup.sample else ''}.json"
        write_json(path, record)
        records[method.key] = record
        if upload:
            hf_store.upload("checkpoints", {stored_path(method.key): path})
        print(f"=== calibration: {method.key} {'stored' if upload else 'written, not uploaded'} after "
              f"{sum(record['seconds'].values()) / 60:.1f} min ===", flush=True)
    return records, clean


def show(chosen: list[methods.Method], records: dict) -> None:
    """The tables of the fits in `records` (method key -> record)."""
    present = [m for m in chosen if m.key in records]
    sample = any(records[m.key]["sample_only"] for m in present)
    print(f"\n=== calibrators on {DEV_ROLE} (PLAN sections 7, 8, 9): {len(present)} of {len(chosen)} methods fitted"
          + (" (A SAMPLE of the split: a test, not a result)" if sample else "") + " ===")
    missing = [m.key for m in chosen if m.key not in records]
    if missing:
        print("not fitted yet: " + ", ".join(missing))
    if not present:
        return
    print("Fitted on router_dev, so not compared here: the methods are compared before and after calibration on\n"
          "final_eval only (PLAN section 9). The NLL below is in-sample, on the points each fit used.")
    width = 40
    print(f"{'':<{width}}|  mIoU (%)  stored   |  NLL: method   global    DeptS     head")
    for m in present:
        r = records[m.key]
        check, fits = r["check"], r["calibrators"]
        stored = "  n/a  " if check["stored_miou"] is None else f"{100 * check['stored_miou']:7.3f}"
        same = "" if check["stored_miou"] is None else ("  same" if abs(check["miou"] - check["stored_miou"]) <= MIOU_TOLERANCE
                                                       else "  DIFFERS")
        print(f"{m.key:<{width}}| {100 * check['miou']:7.3f} {stored}{same:<6}|  {check['nll']:11.4f}"
              + "".join(f"{fits[kind]['nll_fitted']:9.4f}" for kind in calibration.KINDS))
    print(f"\nfitted parameters; temperatures over the fitted points (smallest / mean / largest); iterations (cap)")
    print(f"{'':<{width}}| global T | DeptS T1, T2, k, b; points at the floor {calibration.FLOOR:g} | head T")
    for m in present:
        fits = records[m.key]["calibrators"]
        g, d, h = (fits[kind] for kind in calibration.KINDS)
        p = d["parameters"]

        def spread(t):
            return f"{t['smallest']:.2f}/{t['mean']:.2f}/{t['largest']:.2f}"

        def settled(fit):
            return f"{fit['iterations']}{'!' if fit['reached_cap'] else ''}"

        print(f"{m.key:<{width}}| {g['parameters']['temperature']:7.4f} | {p['t1']:7.3f} {p['t2']:7.3f} {p['k']:8.4f} "
              f"{p['b']:8.4f}; {d['temperatures']['at_floor']:,} ({spread(d['temperatures'])}) | {spread(h['temperatures'])}"
              f" | it. {settled(g)}, {settled(d)}, {settled(h)}")
    changed = {m.key: [kind for kind in calibration.KINDS if records[m.key]["calibrators"][kind]["most_likely_class_changed"]]
               for m in present}
    changed = {key: kinds for key, kinds in changed.items() if kinds}
    print("most likely class: kept at every point by every calibrator" if not changed else
          "most likely class CHANGED at some points: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in changed.items()))
    capped = [f"{m.key} {kind}" for m in present for kind in calibration.KINDS
              if records[m.key]["calibrators"][kind]["reached_cap"]]
    print("every fit settled before its cap" if not capped else
          "REACHED THE CAP of iterations (may not have settled; marked !): " + ", ".join(capped))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", action="store_true", help="only the tables of the stored fits")
    parser.add_argument("--methods", nargs="+", metavar="KEY", help="only these methods (keys of router/methods.py)")
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="holds <expert>/sequences/SS/NNNNNN.npy")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--temperatures", type=Path, metavar="FILE", help="default: results/router/temperatures.json")
    parser.add_argument("--feature-stats", type=Path, metavar="FILE", help="default: results/router/feature_stats.json")
    parser.add_argument("--weights", type=Path, metavar="FILE", help="default: results/router/weights.json")
    parser.add_argument("--frames-per-role", type=int, metavar="N",
                        help="only N frames of router_dev (a test of the pipeline; never uploaded)")
    parser.add_argument("--no-upload", action="store_true", help="keep the fits on the local disk only")
    parser.add_argument("--force", action="store_true", help="replace a stored fit of another recipe")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()

    writing = not (args.table or args.no_upload or args.frames_per_role is not None)
    found = hf_store.check("checkpoints", write=writing)
    print(f"checkpoint repo: {found['repo']} (private{', writable' if writing else ''})", flush=True)
    listing = set(hf_store.listing("checkpoints"))
    folder = results_dir("router") / "calibration"
    configuration = ablations.chosen_configuration(listing, folder / "_repo")
    if configuration is None:
        return 1
    every = methods.every_method(*configuration)
    if args.methods:
        unknown = sorted(set(args.methods) - {m.key for m in every})
        if unknown:
            print(f"STOP: unknown methods {unknown}; the methods are {[m.key for m in every]}")
            return 1
    chosen = [m for m in every if not args.methods or m.key in args.methods]
    if args.table:
        records = {m.key: json.loads(hf_store.download("checkpoints", stored_path(m.key), folder / "_repo")
                                     .read_text(encoding="utf-8")) for m in chosen if stored_path(m.key) in listing}
        show(chosen, records)
        return 0
    records, clean = run(args, chosen, listing, folder)
    show(chosen, records)
    return 0 if clean and all(m.key in records for m in chosen) else 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
