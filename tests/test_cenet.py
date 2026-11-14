"""The range-image expert: config changes, the soft KNN, and one tiny training run (docs/PLAN.md §5.2).

These tests need torch and the patched CENet checkout (`python -m experts.upstream`);
without them they are skipped. The last test also needs a GPU. All data is synthetic.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

import synthetic_scans as synthetic  # tests/synthetic_scans.py; pytest puts this folder on the import path
from experts import cenet, upstream
from protocol import class_weights, dumps, splits

torch = pytest.importorskip("torch")
if not (upstream.folder("cenet") / ".git").exists():
    pytest.skip("no CENet checkout; run `python -m experts.upstream`", allow_module_level=True)

REPO = Path(__file__).resolve().parents[1]
FOLDER = upstream.use("cenet")
KNN_PARAMS = dict(knn=7, search=7, sigma=1.0, cutoff=2.0)   # upstream's post-processing settings


# ---------------------------------------------------------------- configs

def test_the_data_config_differs_from_upstream_only_in_split_and_class_shares():
    ours = cenet.build_data_config(FOLDER)
    theirs = yaml.safe_load((FOLDER / cenet.DATA_CONFIG).read_text(encoding="utf-8"))
    assert ours["split"] == {"train": [0, 1, 2, 3, 4, 5, 7], "valid": [], "test": []}
    assert theirs["split"]["train"] == [0, 1, 2, 3, 4, 5, 6, 7, 9, 10] and theirs["split"]["valid"] == [8]
    assert ours["content"] == class_weights.content("expert_train")
    assert sum(ours["content"].values()) == pytest.approx(1.0) and set(ours["content"]) == set(theirs["content"])
    for key in theirs:
        if key not in ("split", "content"):
            assert ours[key] == theirs[key], key

    # upstream's weight formula on both tables: same classes are rare, values of the same size
    def weights(content):
        share = [0.0] * 20
        for raw, value in content.items():
            share[theirs["learning_map"][raw]] += value
        return [1 / (s + 0.001) for s in share[1:]]

    ratios = [a / b for a, b in zip(weights(ours["content"]), weights(theirs["content"]))]
    assert 0.8 < min(ratios) and max(ratios) < 1.6, ratios


def test_the_stage_configs_are_upstreams_with_the_debug_images_off():
    assert [(s.width, s.epochs) for s in cenet.STAGES] == [(512, 100), (1024, 30), (2048, 30)]
    for stage in cenet.STAGES:
        ours = cenet.build_arch_config(FOLDER, stage)
        theirs = yaml.safe_load((FOLDER / stage.config).read_text(encoding="utf-8"))
        assert theirs["train"]["show_scans"] is True and ours["train"]["show_scans"] is False
        theirs["train"]["show_scans"] = False
        assert ours == theirs
        assert ours["post"]["KNN"]["params"] == KNN_PARAMS
    small = cenet.build_arch_config(FOLDER, cenet.STAGES[0], epochs=2, batch_size=1, workers=0)
    assert (small["train"]["max_epochs"], small["train"]["batch_size"], small["train"]["workers"]) == (2, 1, 0)


def test_epochs_are_counted_across_the_stages():
    epochs = cenet.stage_epochs()
    assert epochs == (100, 30, 30)
    assert cenet.locate(0, epochs) == (0, 0) and cenet.locate(99, epochs) == (0, 99)
    assert cenet.locate(100, epochs) == (1, 0) and cenet.locate(130, epochs) == (2, 0) and cenet.locate(159, epochs) == (2, 29)
    with pytest.raises(ValueError):
        cenet.locate(160, epochs)


def test_the_model_is_built_as_upstreams_trainer_builds_it():
    model = cenet.build_model(cenet.build_arch_config(FOLDER, cenet.STAGES[0]))
    kinds = {type(m).__name__ for m in model.modules()}
    assert "Hardswish" in kinds and "LeakyReLU" not in kinds
    assert sum(p.numel() for p in model.parameters()) == 6_781_968      # the count upstream's trainer prints
    output = model.eval()(torch.zeros(1, 5, 64, 64))
    assert [tuple(o.shape) for o in output] == [(1, 20, 64, 64)] * 4       # main output and three auxiliary heads
    assert torch.allclose(output[0].sum(dim=1), torch.ones(1, 64, 64), atol=1e-5)   # already probabilities


# ---------------------------------------------------------------- soft KNN and lost pixels

def random_scene(seed, height=16, width=96, points=3000, classes=20):
    """Points with random pixels and ranges; a pixel keeps its closest point, as in the range projection."""
    generator = torch.Generator().manual_seed(seed)
    px = torch.randint(0, width, (points,), generator=generator)
    py = torch.randint(0, height, (points,), generator=generator)
    ranges = torch.rand(points, generator=generator, dtype=torch.float64) * 60 + 1
    proj_range = torch.full((height, width), -1.0, dtype=torch.float64)
    order = torch.argsort(ranges, descending=True)
    proj_range[py[order], px[order]] = ranges[order]
    logits = torch.randn(classes, height, width, generator=generator, dtype=torch.float64) * 3
    return px, py, ranges, proj_range, torch.softmax(logits, dim=0)


def test_soft_knn_picks_the_neighbours_of_upstreams_vote():
    """With one-hot pixel outputs, averaging distributions is counting votes: the result must equal upstream's."""
    from postproc.KNN import KNN

    px, py, ranges, proj_range, prob = random_scene(0)
    labels = prob.argmax(dim=0)                                   # per-pixel class, class 0 included
    one_hot = torch.nn.functional.one_hot(labels, 20).permute(2, 0, 1).double()
    theirs = KNN(KNN_PARAMS, 20)(proj_range, ranges, labels, px, py)
    ours = cenet.soft_knn(one_hot, proj_range, ranges, px, py, **KNN_PARAMS)
    assert ours.shape == (3000, 19) and torch.isfinite(ours).all()
    assert torch.equal(ours.argmax(dim=1) + 1, theirs)
    assert torch.allclose(ours.sum(dim=1), torch.ones(3000, dtype=torch.float64))


def slow_soft_knn(prob, proj_range, unproj_range, px, py, knn, search, sigma, cutoff):
    """The docstring of cenet.soft_knn, written out point by point."""
    classes, height, width = prob.shape
    pad = search // 2
    weight = cenet.gaussian_weights(search, sigma).double().reshape(search, search)
    out = torch.zeros(len(px), classes - 1, dtype=torch.float64)
    for i in range(len(px)):
        candidates = []
        for a in range(search):
            for b in range(search):
                y, x = int(py[i]) + a - pad, int(px[i]) + b - pad
                inside = 0 <= y < height and 0 <= x < width
                value = float(proj_range[y, x]) if inside else 0.0     # the image is padded with zeros
                if value < 0:
                    value = float("inf")                                # an empty pixel
                if a == pad and b == pad:
                    value = float(unproj_range[i])                      # the centre is the point itself
                candidates.append((abs(value - float(unproj_range[i])) * float(weight[a, b]), y, x, inside))
        candidates.sort(key=lambda c: c[0])
        mass = torch.zeros(classes - 1, dtype=torch.float64)
        for distance, y, x, inside in candidates[:knn]:
            if distance <= cutoff and inside:
                mass += prob[1:, y, x]
        mass = mass.clamp_min(1e-30)
        out[i] = mass / mass.sum()
    return out


def test_soft_knn_equals_a_point_by_point_reference():
    px, py, ranges, proj_range, prob = random_scene(1, height=10, width=40, points=600)
    ours = cenet.soft_knn(prob, proj_range, ranges, px, py, **KNN_PARAMS)
    reference = slow_soft_knn(prob, proj_range, ranges, px, py, **KNN_PARAMS)
    assert torch.allclose(ours, reference, atol=1e-12)

    # two points in one pixel get different outputs when their ranges differ enough to change the neighbours
    lost = cenet.lost_pixels(proj_range, ranges, px, py)
    assert 0 < int(lost.sum()) < 600
    pixel = py * 40 + px
    owner = {int(p): i for i, p in enumerate(pixel) if not lost[i]}
    differing = sum(not torch.allclose(ours[i], ours[owner[int(pixel[i])]]) for i in torch.nonzero(lost).flatten())
    assert differing > 0.5 * int(lost.sum())


def test_lost_pixels_marks_points_hidden_by_a_closer_point():
    proj_range = torch.tensor([[5.0, -1.0], [2.0, 9.0]])
    #                  pixel (row, column):  (0,0) owner, (0,0) farther, (1,0) owner, (1,1) owner, (1,0) farther
    px = torch.tensor([0, 0, 0, 1, 0])
    py = torch.tensor([0, 0, 1, 1, 1])
    ranges = torch.tensor([5.0, 7.5, 2.0, 9.0, 2.5])
    assert cenet.lost_pixels(proj_range, ranges, px, py).tolist() == [False, True, False, False, True]


def test_a_row_without_any_usable_class_becomes_uniform():
    prob = torch.zeros(20, 4, 4, dtype=torch.float64)
    prob[0] = 1.0                                                   # every pixel says "unlabeled"
    proj_range = torch.full((4, 4), 10.0, dtype=torch.float64)
    out = cenet.soft_knn(prob, proj_range, torch.tensor([10.0], dtype=torch.float64), torch.tensor([1]),
                         torch.tensor([1]), **KNN_PARAMS)
    assert torch.allclose(out, torch.full((1, 19), 1 / 19, dtype=torch.float64))


# ---------------------------------------------------------------- the launcher, on a few synthetic scans

def run(script: str, *args) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-W", "ignore", str(REPO / "scripts" / script), *map(str, args)],
                          capture_output=True, text=True, cwd=REPO, env={**os.environ, "PYTHONUNBUFFERED": "1"})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_train_through_the_stages_with_a_stop_then_dump_and_check(tmp_path):
    frames = {seq: [0, 1] for seq in (0, 1, 2, 3, 4, 5, 7)}        # expert_train: 14 scans
    frames[6] = [0, 550, 1100]                                      # the three router_dev frames a sample of 3 picks
    synthetic.write_tree(tmp_path / "data", frames)
    # upstream hands a local function to its data loader processes, which Windows cannot start
    workers = 0 if os.name == "nt" else 2
    common = ("--data-root", tmp_path / "data", "--work", tmp_path / "work", "--run", "tiny")
    train = (*common, "--stage-epochs", 2, 1, 1, "--batch-size", 1, "--workers", workers, "--no-upload", "--skip-data-check")
    state_file = tmp_path / "work" / "tiny" / "state.json"

    first = run("train_cenet.py", *train, "--until-epoch", 1)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "starting from scratch" in first.stdout and json.loads(state_file.read_text())["epoch"] == 1
    assert "nothing to do" in run("train_cenet.py", *train, "--until-epoch", 1).stdout

    rest = run("train_cenet.py", *train)
    assert rest.returncode == 0, rest.stdout + rest.stderr
    assert "resuming after epoch: 0" in rest.stdout                 # stage 1 continued from its own checkpoint
    state = json.loads(state_file.read_text())
    assert state["epoch"] == 4
    assert [(r["stage"], r["epoch_in_stage"], r["width"]) for r in state["records"]] == \
           [(1, 1, 512), (1, 2, 512), (2, 1, 1024), (3, 1, 2048)]
    assert all(r["iterations"] == 14 for r in state["records"])
    run_folder = tmp_path / "work" / "tiny"
    for stage in (1, 2, 3):
        assert (run_folder / f"stage{stage}" / "SENet").exists()
        assert not (run_folder / f"stage{stage}" / "SENet_valid_best").exists()   # no validation happened
    log = (run_folder / "stage1" / "log.txt").read_text()
    assert "Lr: 1.000e-04 | Epoch: [0][0/14]" in log and "Lr: 1.000e-02 | Epoch: [1][0/14]" in log  # the schedule went on

    other = run("train_cenet.py", *common, "--stage-epochs", 3, 1, 1, "--batch-size", 1, "--workers", workers,
                "--no-upload", "--skip-data-check")
    assert other.returncode == 1 and "another recipe" in other.stdout

    dump = ("--data-root", tmp_path / "data", "--out", tmp_path / "dumps", "--work", tmp_path / "work",
            "--roles", "router_dev", "--frames-per-role", 3, "--workers", 0)
    done = run("dump_cenet.py", *dump, "--run", "tiny")
    assert done.returncode == 0 and "at 64 x 2048" in done.stdout, done.stdout + done.stderr
    for frame in frames[6]:
        points = dumps.scan_path(tmp_path / "data", 6, frame).stat().st_size // 16
        logp = dumps.read_frame(tmp_path / "dumps", "cenet", 6, frame)
        lost = dumps.read_frame(tmp_path / "dumps", "cenet", 6, frame, extra="lost_pixel")
        assert logp.shape == (points, 19) and logp.dtype == np.float16 and lost.shape == (points,) and lost.dtype == bool
    assert "3 were already there" in run("dump_cenet.py", *dump, "--run", "tiny").stdout

    check = run("check_dumps.py", "--dumps", tmp_path / "dumps", "--data-root", tmp_path / "data", "--experts", "cenet",
                "--roles", "router_dev", "--frames-per-role", 3, "--min-accuracy", 0.1)
    assert check.returncode == 0 and "cenet: PASSED" in check.stdout, check.stdout + check.stderr

    # the model the output script builds is the one upstream's trainer trained
    arch, data = cenet.build_arch_config(FOLDER, cenet.STAGES[2], epochs=1, batch_size=1, workers=0), cenet.build_data_config(FOLDER)
    from modules.trainer import Trainer

    trainer = Trainer(arch, data, str(tmp_path / "data" / "dataset"), str(run_folder / "stage3"), resume=True)
    ours = cenet.build_model(arch)
    ours.load_state_dict(torch.load(run_folder / "stage3" / "SENet", map_location="cpu", weights_only=False)["state_dict"])
    image = torch.randn(1, 5, 64, 256).cuda()
    with torch.no_grad():
        assert torch.equal(trainer.model.eval()(image)[0], ours.cuda().eval()(image)[0])

    timing = run("train_cenet.py", "--data-root", tmp_path / "data", "--time-stages", 4, "--batch-size", 1,
                 "--workers", workers, "--skip-data-check")
    assert timing.returncode == 0, timing.stdout + timing.stderr
    assert timing.stdout.count("s per step in the second half") == 3 and "all three stages" in timing.stdout
    assert json.loads(state_file.read_text())["epoch"] == 4          # timing leaves the run alone
