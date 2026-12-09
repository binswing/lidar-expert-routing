"""RQ5: how much each method loses with a sparser sensor, on final_eval (docs/PLAN.md §10, §6 S3; design fixed in §16
on 9 Dec, before this ran).

    python scripts/rq5.py run                    # the whole job: both passes, then the table (meant as a background job)
    python scripts/rq5.py write-sparse           # the sparse copy of sequence 08 (protocol/sparse.py)
    python scripts/rq5.py score --input full     # pass 1: full input, scored on the points the sparser sensor keeps
    python scripts/rq5.py score --input sparse   # pass 2: sparse input
    python scripts/rq5.py table                  # the result, from the stored passes; scores nothing

The sparser sensor keeps the points in the even rows of CENet's range image and loses the others, about half of them
(protocol/sparse.py). Both experts run again, unchanged, on the sparse scans, and every method is computed from those
outputs with everything else as fixed at Gate 2 (scripts/final_eval.py builds and scores them); nothing is retrained
and no calibrator is applied. The reference is the same methods with full input, scored on the same kept points, so
the drop is the effect of the input alone. Each pass is stored once in the checkpoint repo (final_eval/rq5/) before
anything about it is printed, and refused a second time; nothing is chosen from the outcome.

`run`, in an order that keeps the disk below about 48 GB, as in the final_eval session:
  1. if pass 1 is not stored: both experts' outputs for the full scans of sequence 08 (their output scripts, to
     --dumps), then pass 1;
  2. the full outputs of sequence 08 are deleted;
  3. if pass 2 is not stored: the sparse copy (to --sparse-root), a check that every sparse scan is exactly the kept
     points of its full scan, both experts' outputs for it (to --sparse-dumps), then pass 2;
  4. the table.
A stored pass is not computed again, so the job can be started again at any time. Exit code 0 when the table was
printed (score: when the pass was stored).
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import metrics  # noqa: E402
from protocol import dumps, sparse, splits  # noqa: E402
from router import methods, runs  # noqa: E402
from scripts import final_eval, fit_calibration, gate2, hf_store  # noqa: E402
from scripts._common import REPO, results_dir, run_masked, write_json  # noqa: E402

ROLE = "final_eval"
STORE = "final_eval/rq5"
PASSES = ("full", "sparse")
RUNS = {"spunet": ("dump_spunet.py", "spunet-v1"), "cenet": ("dump_cenet.py", "cenet-v1")}
SCRIPTS = Path(__file__).resolve().parent


def stored(which: str) -> tuple[str, str]:
    return f"{STORE}/{which}.json", f"{STORE}/{which}_confusions.npz"


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def launch(command: list[str]) -> int:
    """Run one script as its own process. What it prints goes where this script's output goes."""
    return subprocess.run(command, cwd=REPO).returncode


def listing() -> set[str]:
    return set(hf_store.listing("checkpoints"))


def roots(args: argparse.Namespace, which: str) -> tuple[Path, Path]:
    """(data root, outputs root) of a pass."""
    return (args.data_root, args.dumps) if which == "full" else (args.sparse_root, args.sparse_dumps)


# ---------------------------------------------------------------------------- the steps

def write_sparse(args: argparse.Namespace) -> int:
    frames = list(splits.frames(ROLE))
    missing = [f for f in frames if not dumps.scan_path(args.data_root, *splits.parse_frame_id(f)).exists()]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} scans of {ROLE} are not under {args.data_root}, e.g. {missing[0]}. "
              f"Run scripts/restore_data.py --roles {ROLE} first.")
        return 1
    total = kept = 0
    for name in frames:
        full, part = sparse.write(args.data_root, args.sparse_root, *splits.parse_frame_id(name))
        total, kept = total + full, kept + part
    print(f"sparse copy of {ROLE}: {len(frames)} scans, {kept:,} of {total:,} points kept ({100 * kept / total:.2f}%), "
          f"under {args.sparse_root}", flush=True)
    return 0


def score(args: argparse.Namespace, which: str) -> int:
    """One pass, scored and stored; nothing about its scores is printed before it is stored."""
    found = hf_store.check("checkpoints", write=True)
    print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)
    names = listing()
    folder = results_dir("rq5")
    if stored(which)[0] in names:
        print(f"STOP: RQ5's {which}-input pass is stored already ({stored(which)[0]}); it is never scored again")
        return 1
    if gate2.STORED not in names:
        print(f"STOP: the checkpoint repo holds no Gate 2 result ({gate2.STORED}), which fixes the methods compared here")
        return 1
    gate = json.loads(hf_store.download("checkpoints", gate2.STORED, folder / "_repo").read_text(encoding="utf-8"))
    frames = list(splits.frames(ROLE))
    data_root, dump_root = roots(args, which)
    if which == "sparse":
        differ = [f for f in frames if not sparse.matches(args.data_root, args.sparse_root, *splits.parse_frame_id(f))]
        if differ:
            print(f"STOP: {len(differ)} sparse scans are not exactly the kept points of their full scans, e.g. {differ[0]}. "
                  "Run scripts/rq5.py write-sparse again.")
            return 1
    needed = [(expert, extra) for expert in dumps.EXPERTS for extra in (None, *dumps.EXTRAS[expert])]
    missing = [f for f in frames if not all(dumps.frame_path(dump_root, e, *splits.parse_frame_id(f), extra=x).exists()
                                            for e, x in needed)]
    if missing:
        print(f"STOP: {len(missing)} of {len(frames)} scans lack an expert output under {dump_root}, e.g. {missing[0]}")
        return 1
    setup_args = argparse.Namespace(dumps=dump_root, data_root=data_root, temperatures=args.temperatures,
                                    feature_stats=args.feature_stats, weights=args.weights, workers=args.workers)
    setup = fit_calibration.prepare(setup_args, ROLE)
    if setup is None:
        return 1
    if setup.sample:
        print(f"STOP: RQ5 is scored on all scans of {ROLE} or not at all")
        return 1
    router = gate["choices"]["router"]
    seeds = tuple(args.seeds)
    every = methods.every_method(float(router["lambda_route"]), float(router["tau"]), seeds)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"RQ5, {which} input: {len(frames)} scans of {ROLE}, {len(every)} methods, on {device}; started {now()}. "
          "Only progress is printed until the scores are stored.", flush=True)
    select = (lambda frame: sparse.kept(frame.xyz)) if which == "full" else None
    try:
        predictors, _, inputs = final_eval.build(every, setup, names, folder / "_repo", device)
        results, confusions, extra = final_eval.score(setup_args, frames, predictors, {}, device, select=select)
    except final_eval.Refused as error:
        print(f"STOP: {error}")
        return 1
    first = next(iter(results.values()))["scores"]
    record = {"pass": which, "split": ROLE, "frames": len(frames), "points": first["points"], "seeds": list(seeds),
              "rule": "kept: the even rows of CENet's range image (protocol/sparse.py)",
              "gate2": {name: gate["choices"][name] for name in ("router", "stacking", "best_baseline")},
              "method_list": [dict(vars(m)) for m in every], "sources": setup.sources, "inputs": inputs,
              "methods": results, **extra, "finished_utc": now()}
    path, matrices = folder / f"{which}.json", folder / f"{which}_confusions.npz"
    write_json(path, record)
    np.savez_compressed(matrices, **confusions)
    hf_store.upload("checkpoints", dict(zip(stored(which), (path, matrices))))
    print(f"=== RQ5: the {which}-input pass is stored in the checkpoint repo under {STORE}/ ({now()}) ===", flush=True)
    return 0


def table(args: argparse.Namespace) -> int:
    hf_store.check("checkpoints", write=False)
    names = listing()
    folder = results_dir("rq5")
    missing = [which for which in PASSES if stored(which)[0] not in names]
    if missing:
        print(f"STOP: RQ5's pass{'es' if len(missing) > 1 else ''} {', '.join(missing)} not stored yet")
        return 1
    full, part = (json.loads(hf_store.download("checkpoints", stored(w)[0], folder / "_repo").read_text(encoding="utf-8"))
                  for w in PASSES)
    final = (json.loads(hf_store.download("checkpoints", final_eval.SCORES, folder / "_repo").read_text(encoding="utf-8"))
             if final_eval.SCORES in names else None)
    if full["points"] != part["points"] or full["method_list"] != part["method_list"]:
        print(f"STOP: the two passes did not score the same points with the same methods "
              f"({full['points']:,} and {part['points']:,} points)")
        return 1
    result, lines = analyse(full, part, final)
    write_json(folder / "result.json", result)
    print("\n".join(lines))
    return 0


def analyse(full: dict, part: dict, final: dict | None) -> tuple[dict, list[str]]:
    every = [methods.Method(**m) for m in full["method_list"]]
    table_ = final_eval.families(every)
    cfg = metrics.load_config()

    def value(record: dict, key: str, get):
        return get(record["methods"][key]["scores"])

    def over(keys, get) -> dict:
        f = [value(full, k, get) for k in keys]
        s = [value(part, k, get) for k in keys]
        if None in f or None in s:
            return {"full": None, "sparse": None, "drop": None, "drop_range": None}
        drops = [b - a for a, b in zip(f, s)]
        return {"full": float(np.mean(f)), "sparse": float(np.mean(s)), "drop": float(np.mean(drops)),
                "drop_range": max(drops) - min(drops), "full_values": f, "sparse_values": s}

    def pct(v, width=7):
        return f"{'n/a':>{width}}" if v is None else f"{100 * v:{width}.2f}"

    lines, out = [], {"split": ROLE, "frames": full["frames"], "points": full["points"], "families": {}}
    share = None if final is None else full["points"] / final["points"]
    lines.append(f"\n=== RQ5 on {ROLE} (PLAN section 10; S3 of section 6): {full['frames']} scans; the sparser sensor keeps "
                 f"{full['points']:,} labelled points" + ("" if share is None else f", {100 * share:.2f}% of the "
                 f"{final['points']:,} scored in final_eval") + " ===")
    lines.append("each method with full and with sparse input, scored on the same kept points (mIoU %, means over the "
                 "seeds); the drop is sparse - full (range over the seeds in brackets)")
    width = 48
    lines.append(f"  {'':<{width}} {'full':>7} {'sparse':>7} {'drop':>16} | {'mIoU-17':>7} {'30 m+':>7} | all points, full")
    for label, keys in table_:
        m = over(keys, lambda s: s["miou"])
        seen = over(keys, lambda s: s["miou_seen_classes"])
        far = over(keys, lambda s: s["far"]["miou"])
        stored_all = None if final is None else float(np.mean([final["methods"][k]["scores"]["miou"] for k in keys]))
        spread = f"({100 * m['drop_range']:.2f})" if len(keys) > 1 and m["drop_range"] is not None else ""
        lines.append(f"  {label:<{width}} {pct(m['full'])} {pct(m['sparse'])} {pct(m['drop'])} {spread:>8} | "
                     f"{pct(seen['drop'])} {pct(far['drop'])} | {pct(stored_all)}")
        out["families"][label] = {"keys": keys, "miou": m, "miou_seen_classes": seen, "far": far, "stored_all_points": stored_all}
    for name in ("oracle", "either_right"):
        f, s = full["ceilings"][name]["miou"], part["ceilings"][name]["miou"]
        lines.append(f"  ceiling: {name:<{width - 9}} {pct(f)} {pct(s)} {pct(s - f)}")
        out[name] = {"full": f, "sparse": s}
    edges = cfg["range_bins"]
    bins = [f"{edges[b]:g}+ m" if np.isinf(edges[b + 1]) else f"{edges[b]:g}-{edges[b + 1]:g} m" for b in range(len(edges) - 1)]
    lines.append("drop per range bin (mIoU points, sparse - full, means over the seeds)")
    lines.append(f"  {'':<{width}}" + "".join(f"{b:>10}" for b in bins))
    for label, keys in table_:
        drops = [over(keys, lambda s, i=i: s["range_bins"][i]["miou"])["drop"] for i in range(len(bins))]
        lines.append(f"  {label:<{width}}" + "".join(pct(d, 10) for d in drops))
        out["families"][label]["drop_per_bin"] = drops
    return out, lines


def run(args: argparse.Namespace) -> int:
    """The whole job (see the module text)."""
    hf_store.check("checkpoints", write=True)
    common = ["--workers", str(args.workers), "--seeds", *map(str, args.seeds)]
    for option in ("temperatures", "feature_stats", "weights"):
        if getattr(args, option) is not None:
            common += [f"--{option.replace('_', '-')}", str(getattr(args, option))]
    location = ["--data-root", str(args.data_root), "--dumps", str(args.dumps), "--sparse-root", str(args.sparse_root),
                "--sparse-dumps", str(args.sparse_dumps)]
    for which in PASSES:
        if stored(which)[0] in listing():
            print(f"=== RQ5: the {which}-input pass is stored already; not computed again ===", flush=True)
        else:
            data_root, dump_root = roots(args, which)
            if which == "sparse":
                print(f"=== RQ5: the sparse copy of {ROLE}, started {now()} ===", flush=True)
                if write_sparse(args) != 0:
                    return 1
            for expert, (script, run_name) in RUNS.items():
                print(f"=== RQ5: {expert}'s outputs for the {which} scans, started {now()} ===", flush=True)
                code = launch([sys.executable, str(SCRIPTS / script), "--run", run_name, "--roles", ROLE,
                               "--data-root", str(data_root), "--out", str(dump_root), "--workers", str(args.workers)])
                if code != 0:
                    print(f"STOP: {expert}'s outputs for the {which} scans failed (exit code {code})")
                    return 1
            print(f"=== RQ5: scoring the {which}-input pass, started {now()} ===", flush=True)
            code = launch([sys.executable, str(SCRIPTS / "rq5.py"), "score", "--input", which, *location, *common])
            if code != 0 or stored(which)[0] not in listing():
                print(f"STOP: the {which}-input pass was not stored (exit code {code})")
                return 1
        if which == "full":   # the full outputs of sequence 08 are not needed any more; they would fill the disk
            for expert in dumps.EXPERTS:
                for sequence in sorted({splits.parse_frame_id(f)[0] for f in splits.frames(ROLE)}):
                    shutil.rmtree(Path(args.dumps) / expert / "sequences" / f"{sequence:02d}", ignore_errors=True)
    return table(args)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "write-sparse", "score", "table"))
    parser.add_argument("--input", choices=PASSES, help="score: which pass")
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="the full scans (KITTI layout)")
    parser.add_argument("--dumps", type=Path, default=Path("/tmp/dumps"), help="the experts' outputs for the full scans")
    parser.add_argument("--sparse-root", type=Path, default=Path("/tmp/data_sparse"), help="the sparse copy")
    parser.add_argument("--sparse-dumps", type=Path, default=Path("/tmp/dumps_sparse"),
                        help="the experts' outputs for the sparse scans")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(runs.SEEDS))
    parser.add_argument("--temperatures", type=Path, metavar="FILE", help="default: results/router/temperatures.json")
    parser.add_argument("--feature-stats", type=Path, metavar="FILE", help="default: results/router/feature_stats.json")
    parser.add_argument("--weights", type=Path, metavar="FILE", help="default: results/router/weights.json")
    parser.add_argument("--workers", type=int, default=8, help="parallel readers of the per-frame files")
    args = parser.parse_args()
    if args.command == "score" and args.input is None:
        parser.error("score needs --input full or --input sparse")
    if args.command == "write-sparse":
        return write_sparse(args)
    if args.command == "score":
        return score(args, args.input)
    if args.command == "table":
        return table(args)
    return run(args)


if __name__ == "__main__":
    sys.exit(run_masked(main))
