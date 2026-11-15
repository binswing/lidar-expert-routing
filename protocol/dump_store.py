"""Expert outputs packed for the private outputs repo (docs/PLAN.md §5.3).

    <expert>/source.json            the checkpoint the outputs were made with
    <expert>/seqSS/shardKKK.npz     the outputs of up to 100 consecutive frames of sequence SS
    <expert>/seqSS/shardKKK.json    its description: frames, point counts, sha256
    <expert>/manifest.json          every shard of the expert

A shard holds the stored values of its frames unchanged (protocol/dumps.py: float16
log-probabilities, shape (N, 19), in the point order of the scan), one frame after
the other, with the offset of every frame. Extra per-point arrays of an expert
(CENet: lost_pixel) are stored the same way under the name extra_<name>.

The file is not compressed: float16 log-probabilities are close to noise in their
low bits, and an uncompressed file is read back with one copy.

Only router_train and router_dev are stored. Outputs for final_eval are made in the
final-evaluation session and never stored; outputs for expert_train never exist.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from protocol import dumps, splits

FORMAT_VERSION = 1
FRAMES_PER_SHARD = 100   # about 0.46 GB for 122,000 points per frame
ROLES = ("router_train", "router_dev")
EXTRA_PREFIX = "extra_"


class StoreError(ValueError):
    """Packed expert outputs do not have the agreed form."""


def sequences(roles=ROLES) -> list[int]:
    unknown = sorted(set(roles) - set(ROLES))
    if unknown:
        raise StoreError(f"outputs are stored for {ROLES} only, not for {unknown}")
    return sorted({s for role in roles for s in splits.sequences(role)})


def check_sequence(sequence: int) -> None:
    if sequence not in sequences():
        raise StoreError(f"sequence {sequence:02d} belongs to {splits.role_of(sequence)}; "
                         f"outputs are stored for {ROLES} only")


def shard_plan(sequence: int) -> list[tuple[int, range]]:
    """[(shard number, frame numbers)] for a sequence: consecutive runs of up to 100 frames."""
    check_sequence(sequence)
    total = splits.frames_per_sequence()[sequence]
    return [(k, range(start, min(start + FRAMES_PER_SHARD, total)))
            for k, start in enumerate(range(0, total, FRAMES_PER_SHARD))]


def shard_name(expert: str, sequence: int, shard: int) -> str:
    """Path of a shard inside the outputs repo and inside a local shard folder."""
    if expert not in dumps.EXPERTS:
        raise StoreError(f"unknown expert '{expert}'; expected one of {dumps.EXPERTS}")
    return f"{expert}/seq{sequence:02d}/shard{shard:03d}.npz"


def write_shard(path: Path, sequence: int, frames: range, logps: list[np.ndarray],
                extras: dict[str, list[np.ndarray]] | None = None) -> None:
    """Write the outputs of `frames` (in that order) as one shard file."""
    check_sequence(sequence)
    extras = extras or {}
    if len(logps) != len(frames) or len(frames) == 0 or len(frames) > FRAMES_PER_SHARD:
        raise StoreError(f"{len(logps)} outputs for {len(frames)} frame numbers")
    for number, logp in zip(frames, logps):
        problems = dumps.check_frame(np.asarray(logp), len(logp))["problems"]
        if problems:
            raise StoreError(f"{splits.frame_id(sequence, number)}: " + "; ".join(problems))
    counts = np.array([len(logp) for logp in logps], dtype=np.int64)
    arrays = {}
    for name, values in extras.items():
        if len(values) != len(frames) or any(np.asarray(v).shape != (n,) for v, n in zip(values, counts)):
            raise StoreError(f"extra '{name}' does not have one value per point for every frame")
        arrays[EXTRA_PREFIX + name] = np.concatenate([np.asarray(v) for v in values])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f,
                 format_version=np.int32(FORMAT_VERSION),
                 sequence=np.int32(sequence),
                 frames=np.arange(frames.start, frames.stop, dtype=np.int32),
                 points=counts.astype(np.int32),
                 offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                 logp=np.concatenate(logps),
                 **arrays)


def read_shard(path: Path) -> dict:
    """Load a shard and check that its parts agree with each other."""
    with np.load(path) as data:
        shard = {key: data[key] for key in data.files}
    missing = {"format_version", "sequence", "frames", "points", "offsets", "logp"} - set(shard)
    if missing:
        raise StoreError(f"{path}: missing arrays {sorted(missing)}")
    if int(shard["format_version"]) != FORMAT_VERSION:
        raise StoreError(f"{path}: format version {int(shard['format_version'])}, expected {FORMAT_VERSION}")
    offsets, counts, total = shard["offsets"], shard["points"], len(shard["logp"])
    consistent = (
        shard["logp"].dtype == np.float16 and shard["logp"].shape == (total, dumps.NUM_CLASSES)
        and len(counts) == len(shard["frames"]) and len(offsets) == len(counts) + 1
        and offsets[0] == 0 and offsets[-1] == total and np.array_equal(np.diff(offsets), counts)
        and (counts > 0).all()
        and all(shard[key].shape == (total,) for key in shard if key.startswith(EXTRA_PREFIX))
    )
    if not consistent:
        raise StoreError(f"{path}: the arrays of the shard do not agree with each other")
    return shard


def extra_names(shard: dict) -> list[str]:
    return sorted(key[len(EXTRA_PREFIX):] for key in shard if key.startswith(EXTRA_PREFIX))


def frame_of(shard: dict, index: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(logp, {extra name: values}) of the index-th frame of a loaded shard."""
    lo, hi = int(shard["offsets"][index]), int(shard["offsets"][index + 1])
    return shard["logp"][lo:hi], {name: shard[EXTRA_PREFIX + name][lo:hi] for name in extra_names(shard)}


def build_manifest(expert: str, source: dict, descriptions: list[dict]) -> dict:
    """The list of an expert's shards, with totals per sequence and whether each role is complete."""
    other = sorted({d["file"] for d in descriptions if d["checkpoint_sha256"] != source["checkpoint_sha256"]})
    if other:
        raise StoreError(f"{len(other)} shards were made with another checkpoint, e.g. {other[0]}")
    expected = splits.frames_per_sequence()
    per_sequence = {}
    for seq in sorted({d["sequence"] for d in descriptions}):
        mine = sorted((d for d in descriptions if d["sequence"] == seq), key=lambda d: d["shard"])
        frames = sum(d["frames"] for d in mine)
        per_sequence[f"{seq:02d}"] = {"shards": len(mine), "frames": frames, "points": sum(d["points"] for d in mine),
                                      "bytes": sum(d["bytes"] for d in mine), "complete": frames == expected[seq]}
    return {
        "format_version": FORMAT_VERSION, "expert": expert, "source": source, "frames_per_shard": FRAMES_PER_SHARD,
        "sequences": per_sequence,
        "roles_complete": {role: all(per_sequence.get(f"{s:02d}", {}).get("complete", False)
                                     for s in splits.sequences(role)) for role in ROLES},
        "shards": sorted(descriptions, key=lambda d: (d["sequence"], d["shard"])),
    }
