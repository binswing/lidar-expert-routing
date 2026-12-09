"""RQ5's job (scripts/rq5.py): the two passes over final_eval and the table. Made-up data only.

The made-up world's router_dev scans stand in for final_eval (tests/test_final_eval.py). The experts' output scripts
cannot run here, so the sparse scans get the experts' full outputs cut down to the kept points. Then every method that
works point by point (each expert, both averages, baselines 4 and 5) must score exactly the same in both passes, which
checks that both passes score the same points with the same outputs; the learned methods may differ, since their
inputs (the point density) change with the scan.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

import fusion_world  # noqa: E402
import test_calibration as tc  # noqa: E402
from test_final_eval import world  # noqa: E402,F401  (the made-up world after the calibration fits)
from eval import metrics  # noqa: E402
from protocol import compact, dumps, sparse, splits  # noqa: E402
from router import fusion  # noqa: E402
from scripts import rq5  # noqa: E402

FIXED = ["spunet", "cenet", "mean_prob-T1", "mean_prob-Tk", "mean_logprob-T1", "mean_logprob-Tk", "class_weights",
         "global_weights"]


def locations(tmp) -> tuple:
    return ("--data-root", tmp / "data", "--dumps", tmp / "dumps", "--sparse-root", tmp / "data_sparse",
            "--sparse-dumps", tmp / "dumps_sparse")


def options(arguments: tuple) -> tuple:
    """The world's fitted files, workers and seeds, from the arguments of scripts/final_eval.py."""
    keep = ("--temperatures", "--feature-stats", "--weights", "--workers", "--seeds")
    out = []
    for i, item in enumerate(arguments):
        if item in keep:
            out += [item, arguments[i + 1]]
    return tuple(out)


def sparse_outputs(tmp) -> None:
    """Stand-in for the experts on the sparse scans: their full outputs at the kept points (see the module text)."""
    for expert in dumps.EXPERTS:
        assert dumps.claim(tmp / "dumps_sparse", expert, fusion_world.SOURCE[expert]) is None
    for name in splits.frames("final_eval"):
        sequence, frame = splits.parse_frame_id(name)
        points, _ = sparse.read(tmp / "data", sequence, frame)
        mask = sparse.kept(points[:, :3])
        for expert in dumps.EXPERTS:
            logp = dumps.read_frame(tmp / "dumps", expert, sequence, frame)
            extras = {extra: dumps.read_frame(tmp / "dumps", expert, sequence, frame, extra=extra)[mask]
                      for extra in dumps.EXTRAS[expert]}
            dumps.write_stored(tmp / "dumps_sparse", expert, sequence, frame, logp[mask], extras=extras)   # bit for bit


def stand_in_launch(tmp, patch):
    def launch(command):
        script = command[1].replace("\\", "/").rsplit("/", 1)[-1]
        if script in ("dump_spunet.py", "dump_cenet.py"):
            out = command[command.index("--out") + 1]
            assert command[command.index("--roles") + 1] == "final_eval"
            return 0 if out in (str(tmp / "dumps"), str(tmp / "dumps_sparse")) else 1   # outputs made beforehand
        assert script == "rq5.py"
        return tc.call(patch, rq5, "rq5.py", *command[2:])
    return launch


def test_the_table_waits_for_both_passes(world, capsys):
    tmp, repo, uploads, arguments, patch = world
    assert tc.call(patch, rq5, "rq5.py", "table") == 1
    assert "STOP: RQ5's passes full, sparse not stored yet" in capsys.readouterr().out


def test_a_sparse_scan_that_is_not_the_kept_points_is_refused(world, capsys):
    tmp, repo, uploads, arguments, patch = world
    count = len(uploads)
    assert tc.call(patch, rq5, "rq5.py", "write-sparse", *locations(tmp)) == 0
    assert "points kept" in capsys.readouterr().out
    sparse_outputs(tmp)
    sequence, frame = splits.parse_frame_id(splits.frames("final_eval")[0])
    scan, label = sparse.paths(tmp / "data_sparse", sequence, frame)
    points, labels = sparse.read(tmp / "data_sparse", sequence, frame)
    points[1:].tofile(scan)
    labels[1:].tofile(label)
    assert tc.call(patch, rq5, "rq5.py", "score", "--input", "sparse", *locations(tmp), *options(arguments)) == 1
    assert "are not exactly the kept points of their full scans" in capsys.readouterr().out and len(uploads) == count
    assert tc.call(patch, rq5, "rq5.py", "write-sparse", *locations(tmp)) == 0           # written again
    assert sparse.matches(tmp / "data", tmp / "data_sparse", sequence, frame)


def test_the_job_scores_both_passes_once_on_the_same_points(world, capsys):
    tmp, repo, uploads, arguments, patch = world
    assert tc.call(patch, rq5, "rq5.py", "write-sparse", *locations(tmp)) == 0
    sparse_outputs(tmp)
    count = len(uploads)
    patch.setattr(rq5, "launch", stand_in_launch(tmp, patch))
    capsys.readouterr()
    assert tc.call(patch, rq5, "rq5.py", "run", *locations(tmp), *options(arguments)) == 0
    out = capsys.readouterr().out
    assert len(uploads) == count + 2 and out.isascii()
    full, part = (json.loads((repo / rq5.stored(which)[0]).read_text()) for which in rq5.PASSES)
    for which in rq5.PASSES:
        stored_marker = out.index(f"=== RQ5: the {which}-input pass is stored")
        start = out.index(f"=== RQ5: scoring the {which}-input pass")
        assert "mIoU" not in out[start:stored_marker]                         # nothing about the scores before storing
    # the kept labelled points, counted here from the files
    kept = 0
    evaluator = metrics.Evaluator()
    for name in splits.frames("final_eval"):
        sequence, frame = splits.parse_frame_id(name)
        points, _ = sparse.read(tmp / "data", sequence, frame)
        target = metrics.train_ids(compact.map_labels(sparse.read(tmp / "data", sequence, frame)[1]))
        mask = sparse.kept(points[:, :3]) & (target != metrics.IGNORE)
        kept += int(mask.sum())
        logp = dumps.read_frame(tmp / "dumps_sparse", "spunet", sequence, frame)   # = the full outputs at the kept points
        sparse_mask = (target != metrics.IGNORE)[sparse.kept(points[:, :3])]
        evaluator.add(target[mask], points[mask, :3], prob=fusion.probabilities(logp[sparse_mask]))
    assert full["points"] == part["points"] == kept
    assert full["methods"]["spunet"]["scores"]["miou"] == evaluator.summary()["miou"]
    for key in FIXED:                                     # the same outputs at the same points: the same scores
        for name in ("miou", "accuracy", "miou_seen_classes"):   # from counts: exactly
            assert part["methods"][key]["scores"][name] == full["methods"][key]["scores"][name], (key, name)
        # a sum of floats on the GPU: its order of addition is not fixed, so the last digit may differ
        assert part["methods"][key]["scores"]["nll"] == pytest.approx(full["methods"][key]["scores"]["nll"], rel=1e-12), key
    assert part["ceilings"]["oracle"]["miou"] == full["ceilings"]["oracle"]["miou"]
    assert not (tmp / "dumps" / "spunet" / "sequences" / "06").exists()   # the full outputs were deleted after pass 1
    lines = out[out.index("=== RQ5 on final_eval"):].splitlines()
    row = next(line for line in lines if line.startswith("  baseline 1, spunet alone "))
    assert row.split()[4:7] == [f"{100 * full['methods']['spunet']['scores']['miou']:.2f}"] * 2 + ["0.00"]
    assert "drop per range bin" in out
    result = json.loads((tmp / "results" / "rq5" / "result.json").read_text())
    router = next(v for k, v in result["families"].items() if k.startswith("router"))
    assert router["miou"]["drop"] == pytest.approx(
        part["methods"]["router-lambda1-tau1-seed0"]["scores"]["miou"] - full["methods"]["router-lambda1-tau1-seed0"]["scores"]["miou"])

    # started again: nothing is scored, the table is printed from the stored passes; a pass is never scored twice
    assert tc.call(patch, rq5, "rq5.py", "run", *locations(tmp), *options(arguments)) == 0
    out = capsys.readouterr().out
    assert len(uploads) == count + 2 and out.count("stored already; not computed again") == 2
    assert tc.call(patch, rq5, "rq5.py", "score", "--input", "full", *locations(tmp), *options(arguments)) == 1
    assert "it is never scored again" in capsys.readouterr().out and len(uploads) == count + 2

    # two passes that did not score the same points are never compared
    path = repo / rq5.stored("sparse")[0]
    saved = path.read_text()
    record = json.loads(saved)
    record["points"] += 1
    path.write_text(json.dumps(record))
    assert tc.call(patch, rq5, "rq5.py", "table") == 1
    assert "did not score the same points" in capsys.readouterr().out
    path.write_text(saved)


def test_the_drop_is_sparse_minus_full_per_seed_then_averaged():
    def record(mious):
        bins = [{"from_m": 0, "to_m": None, "points": 1, "miou": m} for m in (mious[0],) * 5]
        method_list, entries = [], {}
        for seed, m in enumerate(mious):
            key = f"router-lambda1-tau1-seed{seed}"
            method_list.append({"key": key, "label": f"router, seed {seed}", "family": "router", "name": key,
                                "variant": None, "seed": seed})
            entries[key] = {"scores": {"miou": m, "miou_seen_classes": m, "far": {"miou": m}, "range_bins": bins}}
        return {"frames": 2, "points": 10, "method_list": method_list, "methods": entries,
                "ceilings": {"oracle": {"miou": 0.9}, "either_right": {"miou": 0.95}}}

    result, lines = rq5.analyse(record([0.60, 0.62]), record([0.50, 0.56]), None)
    router = result["families"]["router"]["miou"]
    assert router["drop"] == pytest.approx(-0.08) and router["drop_range"] == pytest.approx(0.04)   # -0.10 and -0.06
    assert router["full"] == pytest.approx(0.61) and router["sparse"] == pytest.approx(0.53)
    row = next(line for line in lines if line.startswith("  router "))
    assert "-8.00" in row and "(4.00)" in row
