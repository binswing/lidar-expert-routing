"""Tests for the data protocol (docs/PLAN.md §4 and §13).

The expected values below are typed in from PLAN §4 on purpose, independently of
data/splits/semantickitti.yaml: if someone edits the YAML, these tests fail.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from protocol import splits
from protocol.splits import ProtocolError

REPO = Path(__file__).resolve().parents[1]

PLAN_FRAMES_PER_SEQUENCE = {
    0: 4541, 1: 1101, 2: 4661, 3: 801, 4: 271, 5: 2761,
    6: 1101, 7: 1101, 8: 4071, 9: 1591, 10: 1201,
}
PLAN_ROLES = {
    "expert_train": (0, 1, 2, 3, 4, 5, 7),
    "router_train": (9, 10),
    "router_dev": (6,),
    "final_eval": (8,),
}
PLAN_COUNTS = {"expert_train": 15237, "router_train": 2792, "router_dev": 1101, "final_eval": 4071}
STANDARD_TRAIN = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10)  # published SemanticKITTI train split
STANDARD_TRAIN_FRAMES = 19130
TOTAL_FRAMES = 23201


# ---------------------------------------------------------------- roles and counts

def test_frames_per_sequence_match_plan():
    assert splits.frames_per_sequence() == PLAN_FRAMES_PER_SEQUENCE


def test_roles_match_plan():
    assert splits.ROLES == tuple(PLAN_ROLES)
    for role, seqs in PLAN_ROLES.items():
        assert splits.sequences(role) == seqs


def test_roles_disjoint_by_sequence():
    seen = [s for role in splits.ROLES for s in splits.sequences(role)]
    assert len(seen) == len(set(seen))


def test_roles_disjoint_by_frame():
    seen = [f for role in splits.ROLES for f in splits.frames(role)]
    assert len(seen) == len(set(seen)) == TOTAL_FRAMES


def test_union_of_roles_is_exactly_00_to_10():
    union = {s for role in splits.ROLES for s in splits.sequences(role)}
    assert union == set(range(11))


def test_frame_counts():
    for role, count in PLAN_COUNTS.items():
        assert len(splits.frames(role)) == count
    assert sum(len(splits.frames(role)) for role in splits.ROLES) == TOTAL_FRAMES


def test_standard_train_set_is_19130_frames():
    per_seq = splits.frames_per_sequence()
    assert sum(per_seq[s] for s in STANDARD_TRAIN) == STANDARD_TRAIN_FRAMES
    ours = sum(len(splits.frames(r)) for r in ("expert_train", "router_train", "router_dev"))
    assert ours == STANDARD_TRAIN_FRAMES
    assert len(splits.frames("final_eval")) == per_seq[8] == 4071


def test_role_of():
    for role, seqs in PLAN_ROLES.items():
        for s in seqs:
            assert splits.role_of(s) == role
            assert splits.role_of(f"{s:02d}") == role
    for hidden in range(11, 22):
        with pytest.raises(ProtocolError):
            splits.role_of(hidden)
    for nonsense in (22, -1, "xx", None):
        with pytest.raises(ProtocolError):
            splits.role_of(nonsense)


# ---------------------------------------------------------------- checked-in lists

def test_checked_in_lists_match_yaml():
    for role in splits.ROLES:
        text = splits.list_path(role).read_text(encoding="utf-8")
        assert text.endswith("\n")
        assert tuple(text.split()) == splits.frames_from_yaml(role)


def test_lists_are_wellformed_and_in_the_right_sequences():
    pattern = re.compile(r"^\d{2}/\d{6}$")
    for role, seqs in PLAN_ROLES.items():
        listed = splits.frames(role)
        assert all(pattern.match(f) for f in listed)
        assert {int(f[:2]) for f in listed} == set(seqs)
        assert list(listed) == sorted(listed)


def test_make_splits_check_passes():
    out = subprocess.run(
        [sys.executable, "scripts/make_splits.py", "--check"], cwd=REPO, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stdout + out.stderr


# ---------------------------------------------------------------- leakage guard

def test_router_side_roles_hold_no_expert_frames():
    expert = set(splits.frames("expert_train"))
    for role in splits.ROUTER_SIDE_ROLES:
        assert expert.isdisjoint(splits.frames(role))
        splits.check_not_expert(splits.frames(role))  # must not raise


def test_guard_raises_on_injected_expert_frame():
    polluted = list(splits.frames("router_train")) + ["07/000000"]
    with pytest.raises(ProtocolError, match="expert_train"):
        splits.check_not_expert(polluted)
    with pytest.raises(ProtocolError):
        splits.check_not_expert("07/000000")  # a single id, not a list


def test_guard_raises_on_every_expert_sequence():
    for s in PLAN_ROLES["expert_train"]:
        with pytest.raises(ProtocolError):
            splits.check_not_expert([f"{s:02d}/000000"])


def test_guard_fails_closed_on_hidden_and_malformed_frames():
    for bad in ("11/000000", "21/000005", "7/000000", "07/00000", "07-000000", "sequences/07/000000", ""):
        with pytest.raises(ProtocolError):
            splits.check_not_expert([bad])


# ---------------------------------------------------------------- on-disk checks

def _fake_role(root: Path, role: str, points: int = 3) -> None:
    """A tiny KITTI-layout tree: every scan has `points` points and a matching label."""
    per_seq = splits.frames_per_sequence()
    for seq in splits.sequences(role):
        scan_dir = root / "sequences" / f"{seq:02d}" / "velodyne"
        label_dir = root / "sequences" / f"{seq:02d}" / "labels"
        scan_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for i in range(per_seq[seq]):
            (scan_dir / f"{i:06d}.bin").write_bytes(b"\0" * 16 * points)
            (label_dir / f"{i:06d}.label").write_bytes(b"\0" * 4 * points)


def test_check_on_disk_on_a_synthetic_tree(tmp_path):
    role = "router_dev"
    _fake_role(tmp_path, role)
    assert splits.check_on_disk(tmp_path, role) == PLAN_COUNTS[role]

    seq_dir = tmp_path / "sequences" / "06"
    label = seq_dir / "labels" / "000010.label"
    label.unlink()  # missing label
    with pytest.raises(ProtocolError, match="labels missing"):
        splits.check_on_disk(tmp_path, role)

    label.write_bytes(b"\0" * 4 * 2)  # label with the wrong number of points
    with pytest.raises(ProtocolError, match="point count"):
        splits.check_on_disk(tmp_path, role)

    label.write_bytes(b"\0" * 4 * 3)
    assert splits.check_on_disk(tmp_path, role) == PLAN_COUNTS[role]
    (seq_dir / "velodyne" / "001101.bin").write_bytes(b"\0" * 16)  # one scan too many
    with pytest.raises(ProtocolError, match="unexpected scans"):
        splits.check_on_disk(tmp_path, role)


def test_check_on_disk_fails_on_an_empty_root(tmp_path):
    with pytest.raises(ProtocolError):
        splits.check_on_disk(tmp_path, "final_eval")


@pytest.mark.skipif("SEMANTICKITTI_ROOT" not in os.environ, reason="SEMANTICKITTI_ROOT is not set")
def test_on_disk_counts():
    root = os.environ["SEMANTICKITTI_ROOT"]
    for role, count in PLAN_COUNTS.items():
        assert splits.check_on_disk(root, role) == count


# ---------------------------------------------------------------- mutation check

IN_CHILD = "SPLITS_MUTATION_CHILD"


def _copy_repo(dst: Path) -> None:
    for folder in ("protocol", "data/splits", "tests"):
        shutil.copytree(REPO / folder, dst / folder, ignore=shutil.ignore_patterns("__pycache__"))
    (dst / "scripts").mkdir()
    shutil.copy(REPO / "scripts" / "make_splits.py", dst / "scripts")
    shutil.copy(REPO / "pytest.ini", dst)


def _move_seq7_to_router_train(repo: Path, fix_counts: bool) -> None:
    path = repo / "data" / "splits" / "semantickitti.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["roles"]["expert_train"]["sequences"].remove(7)
    cfg["roles"]["router_train"]["sequences"].append(7)
    if fix_counts:
        cfg["roles"]["expert_train"]["expected_frames"] -= 1101
        cfg["roles"]["router_train"]["expected_frames"] += 1101
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")


def _run_suite(repo: Path) -> tuple[int, int]:
    """Run the split tests inside a copy of the repo -> (exit code, number of failed tests)."""
    env = {k: v for k, v in os.environ.items() if k != "SEMANTICKITTI_ROOT"}
    env[IN_CHILD] = "1"
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_splits.py"],
        cwd=repo, env=env, capture_output=True, text=True,
    )
    failed = re.search(r"(\d+) failed", out.stdout)
    return out.returncode, int(failed.group(1)) if failed else 0


@pytest.mark.skipif(IN_CHILD in os.environ, reason="already inside the mutation check")
@pytest.mark.parametrize("mutation", ["none", "yaml_only", "yaml_with_counts", "yaml_with_counts_and_lists"])
def test_moving_seq7_into_router_train_fails_the_suite(tmp_path, mutation, record_property):
    """PLAN §13: moving sequence 7 into router_train must make the suite fail.

    Three versions of the edit, from careless to thorough: only the sequence
    lists; also the expected frame counts; also regenerated frame lists.
    `none` is the control: an untouched copy must pass, so a failure below
    comes from the edit and not from the copying.
    """
    _copy_repo(tmp_path)
    if mutation != "none":
        _move_seq7_to_router_train(tmp_path, fix_counts=mutation != "yaml_only")
    if mutation == "yaml_with_counts_and_lists":
        subprocess.run([sys.executable, "scripts/make_splits.py"], cwd=tmp_path, check=True, capture_output=True)

    code, failed = _run_suite(tmp_path)
    record_property("failed_tests", failed)
    print(f"mutation={mutation}: exit code {code}, {failed} failed")
    if mutation == "none":
        assert (code, failed) == (0, 0)
    else:
        assert code == 1 and failed >= 1
