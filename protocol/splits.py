"""Data protocol for SemanticKITTI (docs/PLAN.md §4).

Roles are whole sequences (drives), so near-duplicate consecutive frames never
cross roles. All code that needs frames gets them from here, so a wrong split
raises ProtocolError instead of leaking silently.

A frame id is the string "SS/NNNNNN" (sequence / scan number), e.g. "08/000123".
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import yaml

SPLIT_DIR = Path(__file__).resolve().parents[1] / "data" / "splits"
SPLIT_YAML = SPLIT_DIR / "semantickitti.yaml"

ROLES = ("expert_train", "router_train", "router_dev", "final_eval")
EXPERT_ROLE = "expert_train"
ROUTER_SIDE_ROLES = ("router_train", "router_dev", "final_eval")

_FRAME_RE = re.compile(r"^(\d{2})/(\d{6})$")

# raw KITTI files: a scan is float32 (x, y, z, remission), a label is uint32
_BYTES_PER_POINT_SCAN = 16
_BYTES_PER_POINT_LABEL = 4


class ProtocolError(RuntimeError):
    """The data protocol (PLAN §4) is, or would be, violated."""


@lru_cache(maxsize=None)
def _config() -> dict:
    """Load the split YAML and refuse to continue if it is inconsistent."""
    with open(SPLIT_YAML, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    per_seq = {int(s): int(n) for s, n in raw["frames_per_sequence"].items()}
    unused = tuple(int(s) for s in raw["unused_sequences"])
    if set(raw["roles"]) != set(ROLES):
        raise ProtocolError(f"roles in {SPLIT_YAML.name} must be exactly {ROLES}, got {sorted(raw['roles'])}")

    roles: dict[str, tuple[int, ...]] = {}
    owner: dict[int, str] = {}
    for role in ROLES:
        seqs = tuple(int(s) for s in raw["roles"][role]["sequences"])
        for s in seqs:
            if s in unused:
                raise ProtocolError(f"sequence {s:02d} is in the hidden test set and can never be used")
            if s not in per_seq:
                raise ProtocolError(f"sequence {s:02d} ({role}) has no frame count")
            if s in owner:
                raise ProtocolError(f"sequence {s:02d} is in both {owner[s]} and {role}")
            owner[s] = role
        expected = int(raw["roles"][role]["expected_frames"])
        actual = sum(per_seq[s] for s in seqs)
        if actual != expected:
            raise ProtocolError(f"{role}: sequences {seqs} hold {actual} frames, expected_frames says {expected}")
        roles[role] = seqs

    missing = sorted(set(per_seq) - set(owner))
    if missing:
        raise ProtocolError(f"labelled sequences without a role: {missing}")
    return {"frames_per_sequence": per_seq, "roles": roles, "owner": owner, "unused": unused}


def frames_per_sequence() -> dict[int, int]:
    """Number of frames in each labelled sequence."""
    return dict(_config()["frames_per_sequence"])


def _check_role(role: str) -> None:
    if role not in ROLES:
        raise ProtocolError(f"unknown role {role!r}; roles are {ROLES}")


def sequences(role: str) -> tuple[int, ...]:
    """Sequence numbers that belong to a role."""
    _check_role(role)
    return _config()["roles"][role]


def role_of(seq: int | str) -> str:
    """Role of a sequence. Raises for the hidden test set (11-21) and unknown sequences."""
    try:
        s = int(seq)
    except (TypeError, ValueError):
        raise ProtocolError(f"not a sequence number: {seq!r}") from None
    cfg = _config()
    if s in cfg["unused"]:
        raise ProtocolError(f"sequence {s:02d} is in the hidden test set and is never used")
    if s not in cfg["owner"]:
        raise ProtocolError(f"sequence {s} is not a SemanticKITTI sequence")
    return cfg["owner"][s]


def frame_id(seq: int, index: int) -> str:
    return f"{int(seq):02d}/{int(index):06d}"


def parse_frame_id(frame: str) -> tuple[int, int]:
    """'SS/NNNNNN' -> (sequence, scan number). Raises ProtocolError on anything else."""
    m = _FRAME_RE.match(frame) if isinstance(frame, str) else None
    if m is None:
        raise ProtocolError(f"malformed frame id {frame!r}; expected 'SS/NNNNNN'")
    return int(m.group(1)), int(m.group(2))


def frames_from_yaml(role: str) -> tuple[str, ...]:
    """The frames a role must contain, derived from the YAML alone."""
    per_seq = _config()["frames_per_sequence"]
    return tuple(frame_id(s, i) for s in sequences(role) for i in range(per_seq[s]))


def list_path(role: str) -> Path:
    _check_role(role)
    return SPLIT_DIR / f"semantickitti_{role}.txt"


@lru_cache(maxsize=None)
def frames(role: str) -> tuple[str, ...]:
    """Frame ids of a role, read from the checked-in list and verified against the YAML."""
    path = list_path(role)
    if not path.exists():
        raise ProtocolError(f"{path} is missing; run `python scripts/make_splits.py`")
    listed = tuple(path.read_text(encoding="utf-8").split())
    if listed != frames_from_yaml(role):
        raise ProtocolError(f"{path.name} differs from {SPLIT_YAML.name}; run `python scripts/make_splits.py --check`")
    return listed


def check_not_expert(frame_ids: Iterable[str]) -> None:
    """Guard for the router side: raise if any frame comes from expert_train.

    Also raises on malformed ids and on sequences 11-21, so it fails closed.
    """
    if isinstance(frame_ids, str):
        frame_ids = [frame_ids]
    bad = []
    for frame in frame_ids:
        seq, _ = parse_frame_id(frame)
        if role_of(seq) == EXPERT_ROLE:
            bad.append(frame)
    if bad:
        raise ProtocolError(
            f"{len(bad)} expert_train frame(s) on the router side, e.g. {bad[:3]}; "
            "the router side must never see frames the experts trained on (PLAN §4, rule 2)"
        )


def _sizes(folder: Path, suffix: str) -> dict[str, int]:
    """stem -> size in bytes, for every file with this suffix in the folder."""
    if not folder.is_dir():
        return {}
    return {e.name[: -len(suffix)]: e.stat().st_size for e in os.scandir(folder) if e.name.endswith(suffix)}


def check_on_disk(root: str | os.PathLike, role: str) -> int:
    """Check that a role's scans and labels exist under a KITTI-layout root.

    `root` is the folder that contains `sequences/SS/velodyne/NNNNNN.bin` and
    `sequences/SS/labels/NNNNNN.label`. Every expected frame must be present,
    no extra frame may sit in those sequences, and each label file must have
    exactly one entry per point of its scan. Returns the number of frames checked.
    """
    root = Path(root)
    per_seq = _config()["frames_per_sequence"]
    problems: list[str] = []
    checked = 0
    for seq in sequences(role):
        seq_dir = root / "sequences" / f"{seq:02d}"
        scans = _sizes(seq_dir / "velodyne", ".bin")
        labels = _sizes(seq_dir / "labels", ".label")
        expected = {f"{i:06d}" for i in range(per_seq[seq])}
        for name, found in (("scans", scans), ("labels", labels)):
            missing = sorted(expected - set(found))
            extra = sorted(set(found) - expected)
            if missing:
                problems.append(f"seq {seq:02d}: {len(missing)} {name} missing, e.g. {missing[0]}")
            if extra:
                problems.append(f"seq {seq:02d}: {len(extra)} unexpected {name}, e.g. {extra[0]}")
        for stem in sorted(expected & set(scans) & set(labels)):
            n_scan, rem = divmod(scans[stem], _BYTES_PER_POINT_SCAN)
            if rem or n_scan * _BYTES_PER_POINT_LABEL != labels[stem]:
                problems.append(f"seq {seq:02d}/{stem}: scan and label sizes disagree on the point count")
            else:
                checked += 1
    if problems:
        shown = "\n  ".join(problems[:10])
        raise ProtocolError(f"{role} on disk under {root} has {len(problems)} problem(s):\n  {shown}")
    return checked
