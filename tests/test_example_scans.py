"""The example scans of the report (scripts/example_scans.py): the rule that picks them, the pictures, the LaTeX, and the
script on a made-up world. Made-up data only."""
from __future__ import annotations

import json
import re
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

import fusion_world  # noqa: E402  (tests/fusion_world.py)
import synthetic_scans as synthetic  # noqa: E402
from protocol import splits  # noqa: E402
from router import runs  # noqa: E402
from scripts import _common, eval_fusion, example_scans as ex, gate2, train_router  # noqa: E402

C = 19


# ---------------------------------------------------------------------------- the rule

def test_the_scans_are_the_largest_gain_the_median_and_the_largest_loss():
    assert ex.choose(np.array([0.1, -0.3, 0.0, 0.4, -0.1])) == {"gain": 3, "median": 2, "loss": 1}
    assert ex.choose(np.array([0.2, 0.1, 0.4, 0.3]))["median"] == 0               # even: the lower of the two middle ones
    assert ex.choose(np.zeros(5)) == {"gain": 4, "median": 2, "loss": 0}          # equal: the order of the scans
    with pytest.raises(ValueError, match="at least 3"):
        ex.choose(np.array([0.1, 0.2]))


def test_every_point_has_one_outcome():
    first, second = np.array([1, 1, 0, 0], dtype=bool), np.array([1, 0, 1, 0], dtype=bool)
    assert ex.outcome(first, second).tolist() == [ex.BOTH_RIGHT, ex.FIRST_ONLY, ex.SECOND_ONLY, ex.NEITHER_RIGHT]


def test_the_square_holds_the_most_points_and_prefers_the_sensor():
    rng = np.random.default_rng(0)
    crowd = np.concatenate([rng.uniform(-4, 4, (500, 3)) + [42, -31, 0], rng.uniform(-60, 60, (100, 3))])
    window = ex.busiest_window(crowd, 40.0)
    assert window.holds(crowd[:500]).all()
    counts = [ex.Window(x, y, 40.0).holds(crowd).sum() for x in np.arange(-60, 61, 5.0) for y in np.arange(-60, 61, 5.0)]
    assert window.holds(crowd).sum() == max(counts)                              # against every square, one by one
    alone = ex.busiest_window(np.array([[3.0, 2.0, 0.0]]), 40.0)                  # many squares hold it: the nearest one
    assert (alone.x, alone.y) == (0.0, 0.0)
    nothing = ex.busiest_window(np.zeros((0, 3)), 40.0)
    assert (nothing.x, nothing.y) == (0.0, 0.0)


# ---------------------------------------------------------------------------- the pictures

def test_up_is_ahead_left_is_left_and_the_highest_point_is_seen():
    window = ex.Window(0.0, 0.0, 10.0)
    ahead, left, low, high, outside = [4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [-3.0, -3.0, 0.0], [-3.0, -3.0, 2.0], [40.0, 0.0, 0.0]
    index = ex.seen_from_above(np.array([ahead, left, high, low, outside], dtype=np.float32), window, 100, dot=3)
    centre = {point: np.argwhere(index == point).mean(axis=0).tolist() for point in (0, 1, 2)}
    assert centre == {0: [10.0, 50.0], 1: [50.0, 10.0], 2: [80.0, 80.0]}          # (row, column), from the upper left
    assert set(np.unique(index)) == {-1, 0, 1, 2}                                 # 3 lies under 2, 4 is outside
    assert (index >= 0).sum() == 3 * 9
    moved = ex.seen_from_above(np.array([outside], dtype=np.float32), ex.Window(40.0, 0.0, 10.0), 100, dot=1)
    assert np.argwhere(moved == 0).tolist() == [[50, 50]]
    corner = ex.seen_from_above(np.array([[5.0, 5.0, 0.0]], dtype=np.float32), window, 100, dot=3)
    assert (corner == 0).sum() == 4                                               # cut at the edge, not wrapped round


def test_the_weight_has_the_colours_of_the_experts():
    colours = ex.weight_colour(np.array([0.5, 0.75, 1.0, 0.25, 0.0, 0.625]))
    assert colours[0].tolist() == list(ex.BOTH)
    assert colours[1].tolist() == colours[2].tolist() == list(ex.BLUE)            # full at 0.25 from an even split
    assert colours[3].tolist() == colours[4].tolist() == list(ex.ORANGE)
    assert colours[5].tolist() == np.rint((np.array(ex.BOTH) + ex.BLUE) / 2).tolist()
    assert len(np.unique(ex.weight_colour(np.linspace(0, 1, 5000)), axis=0)) == 2 * ex.WEIGHT_STEPS + 1


def test_a_picture_shows_the_points_the_bar_and_the_sensor(tmp_path):
    window = ex.Window(0.0, 0.0, 40.0)
    xyz = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
    index = ex.seen_from_above(xyz, window, 480)
    image = ex.picture(index, np.array([ex.GREEN, ex.MAGENTA]), window)
    assert image[120, 240].tolist() == list(ex.GREEN) and image[240, 120].tolist() == list(ex.MAGENTA)
    assert image[240, 240].tolist() == list(ex.INK)                               # the cross at the sensor
    bar = (image[480 - 18] == ex.INK).all(axis=1).sum()
    assert bar == 10 * 480 / 40                                                   # 10 m
    elsewhere = ex.picture(index, np.array([ex.GREEN, ex.MAGENTA]), ex.Window(60.0, 0.0, 40.0))
    assert elsewhere[240, 240].tolist() == list(ex.WHITE)                         # the sensor is not in this square
    whole = ex.sheet([[image, elsewhere], [elsewhere, image]])
    assert whole.shape == (2 * 480 + ex.GAP, 2 * 480 + ex.GAP, 3)
    ex.save_png(tmp_path / "a.png", whole)
    assert np.array_equal(np.array(Image.open(tmp_path / "a.png").convert("RGB")), whole)   # nothing is lost
    many = np.random.default_rng(0).integers(0, 256, (40, 40, 3), dtype=np.uint8)            # more than 256 colours
    ex.save_png(tmp_path / "b.png", many)
    assert np.array_equal(np.array(Image.open(tmp_path / "b.png").convert("RGB")), many)


def test_a_notebook_carries_the_pictures(tmp_path):
    first, last = b"an older copy", bytes(range(256)) * 40
    outputs = [{"output_type": "stream", "text": ["before\n", ex.printed("example_routing.png", first) + "\n"]},
               {"output_type": "display_data", "data": {"text/plain": "x\n" + ex.printed("example_routing.png", last) + "\ny"}}]
    notebook = tmp_path / "29.ipynb"
    notebook.write_text(json.dumps({"cells": [{"cell_type": "markdown"}, {"cell_type": "code", "outputs": outputs}]}))
    assert ex.unpack(notebook, tmp_path) == [tmp_path / "example_routing.png"]
    assert (tmp_path / "example_routing.png").read_bytes() == last


# ---------------------------------------------------------------------------- the script

def experts(expert, target, xyz, rng):
    """Each expert right on most points, wrong in other places than the other one."""
    wrong = rng.random(len(target)) < (0.35 if (expert == "spunet") else 0.2)
    labelled = target != 255
    logits = rng.normal(0, 1, (len(target), C))
    logits[np.flatnonzero(labelled), np.where(wrong, (target + 3) % C, target)[labelled]] += 4.0
    return logits, ({"lost_pixel": rng.random(len(target)) < 0.2} if expert == "cenet" else {})


def call(monkeypatch, module, name, *argv) -> int:
    monkeypatch.setattr(sys, "argv", [name, *map(str, argv)])
    return _common.run_masked(module.main)


@pytest.fixture
def world(tmp_path, monkeypatch, capsys):
    """The checkpoint repo after Gate 2 with the router's seed 0 and the stored average, and the scans on disk."""
    names, uploads, common = fusion_world.build(tmp_path, monkeypatch, experts, frames_per_role=5)
    common = fusion_world.make_real(tmp_path, monkeypatch, names, common)
    repo = fusion_world.fake_repo(tmp_path, monkeypatch, uploads)
    weights = tmp_path / "real_weights.json"
    weights.write_text(json.dumps({"sample_only": False, "temperatures": fusion_world.T, "sources": fusion_world.SOURCE,
                                   "class_weights": {}, "global_weights": {}}))
    assert call(monkeypatch, train_router, "train_router.py", "--lambda-route", 1, "--tau", 1, *common, "--epochs", 2) == 0
    paths = ("--dumps", tmp_path / "dumps", "--data-root", tmp_path / "data")
    assert call(monkeypatch, eval_fusion, "eval_fusion.py", "--role", "router_dev", *paths, "--store") == 0
    (repo / gate2.STORED).write_text(json.dumps({"choices": {"router": {"lambda_route": 1.0, "tau": 1.0}}}))
    synthetic.write_tree(tmp_path / "data", {s: [f] for _, s, f in ex.middle_scans() if s != 6}, seed=5)
    temperatures, stats = common[common.index("--temperatures") + 1], common[common.index("--feature-stats") + 1]
    capsys.readouterr()
    uploads.clear()
    return tmp_path, repo, uploads, names, (*paths, "--temperatures", temperatures, "--feature-stats", stats, "--weights",
                                            weights, "--workers", 2)


def balanced(text: str) -> bool:
    text = text.replace(r"\\", "")
    return text.count("{") == text.count("}") and re.findall(r"\\begin\{(\w+)\}", text) == re.findall(r"\\end\{(\w+)\}", text)


def test_both_figures_are_drawn_from_the_scored_methods_and_stored(world, monkeypatch, capsys):
    tmp, repo, uploads, names, arguments = world
    assert call(monkeypatch, ex, "example_scans.py", *arguments, "--print-png") == 0
    out = capsys.readouterr().out
    files = ["examples.json", "example_labels.png", "example_labels.tex", "example_routing.png", "example_routing.tex"]
    assert uploads == [("checkpoints", sorted(f"examples/{name}" for name in files))]
    assert out.isascii() and "STOP" not in out and out.count("(stored: ") == 2
    routing, labels = Image.open(repo / "examples/example_routing.png"), Image.open(repo / "examples/example_labels.png")
    assert routing.size == (4 * 480 + 3 * ex.GAP, 3 * 480 + 2 * ex.GAP) and labels.size == (3 * 640 + 2 * ex.GAP, 640)

    record = json.loads((repo / "examples/examples.json").read_text())
    assert [s["frame"] for s in record["labels"]["shown"]] == ["06/000550", "09/000795", "10/000600"]
    routing = record["routing"]
    per_scan = routing["accuracy_difference_per_scan"]
    assert list(per_scan) == list(names["router_dev"]) and routing["scans"] == 5 and routing["sample_only"] is False
    ranked = sorted(per_scan, key=per_scan.get)
    assert [(s["why"], s["frame"]) for s in routing["shown"]] == [("gain", ranked[-1]), ("median", ranked[2]), ("loss", ranked[0])]
    for shown in routing["shown"]:
        accuracy = shown["accuracy"]
        assert accuracy["router"] - accuracy["average"] == pytest.approx(shown["difference"], abs=1e-12)
        assert sum(shown["methods_in_window"]) == sum(shown["experts_in_window"]) == shown["window"]["points"] > 0
        gained, lost = shown["methods_in_window"][ex.FIRST_ONLY], shown["methods_in_window"][ex.SECOND_ONLY]
        assert sum(m["points"] for m in shown["average_mistakes"]) <= gained
        assert sum(m["points"] for m in shown["router_mistakes"]) <= lost
        assert all(m["true"] != m["said"] for m in shown["average_mistakes"] + shown["router_mistakes"])
        assert 0 < shown["differing_points_drawn"] <= gained + lost
        assert 0 < shown["weight_on_spunet_in_window"]["all"] < 1

    for which in ("labels", "routing"):
        source = (repo / f"examples/example_{which}.tex").read_text()
        assert balanced(source) and f"example_{which}.png" in source and source in out
        assert not re.search(r"(?<!\\)_", source.replace(f"example_{which}.png", ""))        # no bare underscore
    assert ranked[-1] in source and "from all 5" in source

    notebook = tmp / "saved.ipynb"                                 # the notebook as downloaded
    notebook.write_text(json.dumps({"cells": [{"outputs": [{"text": out}]}]}))
    (tmp / "results/examples/example_routing.png").unlink()
    assert call(monkeypatch, ex, "example_scans.py", "--unpack", notebook) == 0
    assert (tmp / "results/examples/example_routing.png").read_bytes() == (repo / "examples/example_routing.png").read_bytes()


def test_nothing_is_drawn_when_the_scores_or_the_files_do_not_fit(world, monkeypatch, capsys):
    tmp, repo, uploads, names, arguments = world
    stored = repo / runs.fusion_report_path("as-stored")
    content = stored.read_text()
    report = json.loads(content)
    report["methods"]["mean_prob"]["miou"] += 1e-4
    stored.write_text(json.dumps(report))
    assert call(monkeypatch, ex, "example_scans.py", *arguments, "--only", "routing") == 1
    assert "does not reproduce the stored mIoU of mean_prob-T1" in capsys.readouterr().out
    stored.write_text(content)
    assert not (tmp / "results/examples/example_routing.png").exists() and uploads == []

    assert call(monkeypatch, ex, "example_scans.py", *arguments, "--only", "routing", "--seed", 1) == 1      # not trained here
    assert "router-lambda1-tau1-seed1 is not in the checkpoint repo" in capsys.readouterr().out
    assert call(monkeypatch, ex, "example_scans.py", "--only", "labels", "--data-root", tmp / "nowhere", "--no-upload") == 1
    assert "STOP: 06/000550, 09/000795, 10/000600 not under" in capsys.readouterr().out and uploads == []


def test_a_sample_is_marked_and_not_uploaded(world, monkeypatch, capsys):
    tmp, repo, uploads, names, arguments = world
    assert call(monkeypatch, ex, "example_scans.py", *arguments, "--only", "routing", "--frames-per-role", 3) == 0
    out = capsys.readouterr().out
    assert "A SAMPLE of the split" in out and uploads == [] and "(stored: " not in out
    assert json.loads((tmp / "results/examples/examples.json").read_text())["routing"]["sample_only"] is True


def test_only_router_side_scans_are_shown():
    scans = ex.middle_scans()
    assert scans == [("router_dev", 6, 550), ("router_train", 9, 795), ("router_train", 10, 600)]
    splits.check_not_expert([splits.frame_id(s, f) for _, s, f in scans])
    assert "final_eval" not in ex.LABEL_ROLES and ex.DEV_ROLE == "router_dev"
    assert len(set(ex.CLASS_COLOURS)) == C
