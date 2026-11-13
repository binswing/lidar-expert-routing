"""The compact data format (docs/PLAN.md §12, DECISION).

KITTI stores a scan as N points of four float32 numbers: x, y, z in metres and
remission (the strength of the returned laser pulse, 0..1). SemanticKITTI adds one
uint32 label per point. That is 20 bytes per point. The compact format keeps 8:

    xyz        int16 (N, 3)  centimetres, round(100 * metres); needs |coordinate| < 327 m
    intensity  uint8 (N,)    round(255 * remission)
    label      uint8 (N,)    mapped label 0..19 (0 = unlabeled), configs/semantickitti_classes.yaml

Points keep their order, so point i of a restored scan is point i of the original.

Frames are stored in shards: one .npz file holds up to 500 consecutive frames of one
sequence, concatenated, plus where each frame starts. A restored frame has
x = xyz / 100 and remission = intensity / 255 as float32, and its .label file holds
`learning_map_inv[label]`, a raw label that upstream code maps back to the same class.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from protocol import splits

FORMAT_VERSION = 1
FRAMES_PER_SHARD = 500
CM_PER_M = 100.0
MAX_ABS_M = 327.0            # int16 holds up to 32767 cm
MAX_XYZ_ERROR_M = 0.005      # rounding to 1 cm moves a coordinate by at most half a centimetre
MAX_INTENSITY_ERROR = 0.5 / 255
NUM_MAPPED = 20              # 0 = unlabeled, 1..19 = the classes
_UNKNOWN = 255               # marks raw labels that are not in learning_map

CLASSES_YAML = Path(__file__).resolve().parents[1] / "configs" / "semantickitti_classes.yaml"


class CompactError(ValueError):
    """A scan or shard that does not fit the compact format."""


@lru_cache(maxsize=1)
def label_tables() -> tuple[np.ndarray, np.ndarray]:
    """(raw label -> mapped label, as uint8 with 255 for unknown raw labels; mapped label -> raw label)."""
    cfg = yaml.safe_load(CLASSES_YAML.read_text(encoding="utf-8"))
    to_mapped = np.full(2**16, _UNKNOWN, dtype=np.uint8)
    for raw, mapped in cfg["learning_map"].items():
        to_mapped[raw] = mapped
    to_raw = np.zeros(NUM_MAPPED, dtype=np.uint32)
    for mapped, raw in cfg["learning_map_inv"].items():
        to_raw[mapped] = raw
    if not np.array_equal(to_mapped[to_raw], np.arange(NUM_MAPPED)):
        raise CompactError("learning_map_inv is not an inverse of learning_map")
    return to_mapped, to_raw


def map_labels(raw_labels: np.ndarray) -> np.ndarray:
    """Raw .label entries -> mapped labels 0..19. The upper 16 bits (instance id) are dropped."""
    mapped = label_tables()[0][np.asarray(raw_labels, dtype=np.uint32) & 0xFFFF]
    if (mapped == _UNKNOWN).any():
        unknown = np.unique((np.asarray(raw_labels, dtype=np.uint32) & 0xFFFF)[mapped == _UNKNOWN])
        raise CompactError(f"raw labels missing from learning_map: {unknown.tolist()}")
    return mapped


def encode_frame(points: np.ndarray, raw_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """One scan and its labels -> (xyz int16, intensity uint8, label uint8, errors).

    `points` is the float32 (N, 4) content of a .bin file and `raw_labels` the uint32
    (N,) content of its .label file. `errors` holds the largest rounding errors, measured
    against the original values. Raises CompactError if the scan does not fit the format.
    """
    points = np.asarray(points)
    raw_labels = np.asarray(raw_labels)
    if points.ndim != 2 or points.shape[1] != 4 or points.dtype != np.float32:
        raise CompactError(f"a scan must be float32 (N, 4), got {points.dtype} {points.shape}")
    if len(points) == 0:
        raise CompactError("empty scan")
    if raw_labels.shape != (len(points),):
        raise CompactError(f"{len(points)} points but {raw_labels.shape} labels")
    if not np.isfinite(points).all():
        raise CompactError("scan contains NaN or infinity")

    metres = points[:, :3].astype(np.float64)
    if np.abs(metres).max() >= MAX_ABS_M:
        raise CompactError(f"coordinate {np.abs(metres).max():.2f} m does not fit int16 centimetres (< {MAX_ABS_M} m)")
    centimetres = np.rint(metres * CM_PER_M)
    remission = points[:, 3].astype(np.float64)
    if remission.min() < 0.0 or remission.max() > 1.0:
        raise CompactError(f"remission outside [0, 1]: {remission.min()} .. {remission.max()}")
    levels = np.rint(remission * 255.0)

    errors = {"xyz_m": float(np.abs(centimetres / CM_PER_M - metres).max()),
              "intensity": float(np.abs(levels / 255.0 - remission).max())}
    if errors["xyz_m"] > MAX_XYZ_ERROR_M + 1e-9 or errors["intensity"] > MAX_INTENSITY_ERROR + 1e-9:
        raise CompactError(f"rounding error above the format's bound: {errors}")
    return centimetres.astype(np.int16), levels.astype(np.uint8), map_labels(raw_labels), errors


def decode_frame(xyz: np.ndarray, intensity: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compact arrays of one frame -> (points float32 (N, 4), raw labels uint32 (N,)) as written to .bin and .label."""
    points = np.empty((len(xyz), 4), dtype=np.float32)
    points[:, :3] = xyz.astype(np.float64) / CM_PER_M
    points[:, 3] = intensity.astype(np.float64) / 255.0
    return points, label_tables()[1][label]


# ---------------------------------------------------------------------------- shards

def shard_plan(sequence: int, first_frames: int | None = None) -> list[tuple[int, range]]:
    """[(shard number, frame numbers)] for a sequence: consecutive runs of up to 500 frames.

    `first_frames` limits the sequence to its first frames (smoke tests only).
    """
    total = splits.frames_per_sequence()[sequence]
    if first_frames is not None:
        total = min(total, first_frames)
    return [(k, range(start, min(start + FRAMES_PER_SHARD, total)))
            for k, start in enumerate(range(0, total, FRAMES_PER_SHARD))]


def shard_name(sequence: int, shard: int) -> str:
    """Path of a shard inside the data repo and inside a local shard folder."""
    return f"seq{sequence:02d}/shard{shard:03d}.npz"


def write_shard(path: Path, sequence: int, frames: range, encoded: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
    """Write the encoded frames (in the order of `frames`) as one shard file."""
    if len(encoded) != len(frames) or len(frames) == 0 or len(frames) > FRAMES_PER_SHARD:
        raise CompactError(f"{len(encoded)} encoded frames for {len(frames)} frame numbers")
    counts = np.array([len(xyz) for xyz, _, _ in encoded], dtype=np.int64)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f,
                 format_version=np.int32(FORMAT_VERSION),
                 sequence=np.int32(sequence),
                 frames=np.arange(frames.start, frames.stop, dtype=np.int32),
                 points=counts.astype(np.int32),
                 offsets=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
                 xyz=np.concatenate([xyz for xyz, _, _ in encoded]),
                 intensity=np.concatenate([intensity for _, intensity, _ in encoded]),
                 label=np.concatenate([label for _, _, label in encoded]))


def read_shard(path: Path) -> dict:
    """Load a shard and check that its parts agree with each other."""
    with np.load(path) as data:
        shard = {key: data[key] for key in data.files}
    missing = {"format_version", "sequence", "frames", "points", "offsets", "xyz", "intensity", "label"} - set(shard)
    if missing:
        raise CompactError(f"{path}: missing arrays {sorted(missing)}")
    if int(shard["format_version"]) != FORMAT_VERSION:
        raise CompactError(f"{path}: format version {int(shard['format_version'])}, expected {FORMAT_VERSION}")
    offsets, counts, total = shard["offsets"], shard["points"], len(shard["xyz"])
    consistent = (
        shard["xyz"].dtype == np.int16 and shard["xyz"].shape == (total, 3)
        and shard["intensity"].dtype == np.uint8 and shard["intensity"].shape == (total,)
        and shard["label"].dtype == np.uint8 and shard["label"].shape == (total,)
        and len(counts) == len(shard["frames"]) and len(offsets) == len(counts) + 1
        and offsets[0] == 0 and offsets[-1] == total and np.array_equal(np.diff(offsets), counts)
        and (counts > 0).all() and int(shard["label"].max()) < NUM_MAPPED
    )
    if not consistent:
        raise CompactError(f"{path}: the arrays of the shard do not agree with each other")
    return shard


def frame_of(shard: dict, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(xyz, intensity, label) of the index-th frame of a loaded shard."""
    lo, hi = int(shard["offsets"][index]), int(shard["offsets"][index + 1])
    return shard["xyz"][lo:hi], shard["intensity"][lo:hi], shard["label"][lo:hi]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**24), b""):
            digest.update(block)
    return digest.hexdigest()
