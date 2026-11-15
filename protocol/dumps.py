"""Expert outputs, one file per frame per expert (docs/PLAN.md §5.3).

    <root>/<expert>/sequences/SS/NNNNNN.npy          float16, shape (N, 19)
    <root>/<expert>/sequences/SS/NNNNNN.<extra>.npy  optional, one value per point (CENet: lost_pixel)

Row i is the log of the expert's class distribution for point i of the scan's .bin
file, in that file's point order. Column c is train id c (0 = car ... 18 = traffic-sign).

Outputs exist for router-side frames only. Writing one for an expert_train frame
raises protocol.splits.ProtocolError (PLAN §4 rule 2).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from protocol import splits

NUM_CLASSES = 19
SUM_TOLERANCE = 1e-3  # every stored row: |sum(exp(row)) - 1| <= this
EXPERTS = ("spunet", "cenet")
EXTRAS = {"spunet": (), "cenet": ("lost_pixel",)}  # extra per-point arrays stored beside an expert's output


class DumpError(ValueError):
    """An expert output does not have the agreed form."""


def frame_path(root: Path, expert: str, sequence: int, frame: int, extra: str | None = None) -> Path:
    if expert not in EXPERTS:
        raise DumpError(f"unknown expert '{expert}'; expected one of {EXPERTS}")
    name = f"{frame:06d}.npy" if extra is None else f"{frame:06d}.{extra}.npy"
    return Path(root) / expert / "sequences" / f"{sequence:02d}" / name


def scan_path(data_root: Path, sequence: int, frame: int) -> Path:
    """The .bin file of a scan in the KITTI layout under <data_root>/dataset."""
    return Path(data_root) / "dataset" / "sequences" / f"{sequence:02d}" / "velodyne" / f"{frame:06d}.bin"


def sample_frames(role: str, per_role: int | None) -> list[str]:
    """All frames of a role, or `per_role` of them spread evenly over it."""
    frames = list(splits.frames(role))
    if per_role is None or per_role >= len(frames):
        return frames
    return [frames[i] for i in np.linspace(0, len(frames) - 1, per_role).round().astype(int)]


def claim(root: Path, expert: str, source: dict) -> str | None:
    """Tie the output folder of an expert to one checkpoint.

    `source` describes the checkpoint (it must hold "checkpoint_sha256"). The first call
    records it in <root>/<expert>/source.json. A later call with another checkpoint
    returns a message saying so (and the caller stops); otherwise None.
    """
    import json

    record = Path(root) / expert / "source.json"
    if record.exists():
        found = json.loads(record.read_text(encoding="utf-8"))
        if found["checkpoint_sha256"] != source["checkpoint_sha256"]:
            return (f"{record.parent} holds outputs of another checkpoint (epoch {found.get('epoch')}). "
                    "Delete that folder or pass another --out.")
        return None
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(source, indent=2), encoding="utf-8")
    return None


def row_sum_error(logp: np.ndarray) -> np.ndarray:
    """|sum(exp(row)) - 1| for every row, computed in float64."""
    return np.abs(np.exp(logp.astype(np.float64)).sum(axis=1) - 1.0)


def to_fp16(logp: np.ndarray) -> np.ndarray:
    """Check log-probabilities of shape (N, 19) and store them as float16.

    float16 keeps about 3 significant digits, so rounding moves the sum of exp(row) a
    little: by 0.0009 for a uniform row, less for a peaked one. A row that would end up
    outside SUM_TOLERANCE (only contrived rows do) is corrected: single values are moved
    to the neighbouring float16 number until the row is within half the tolerance.
    Rounding can also swap the two most likely classes of a row when their
    log-probabilities are closer than float16 can tell apart (about 0.002).
    """
    logp = np.asarray(logp)
    if logp.ndim != 2 or logp.shape[1] != NUM_CLASSES:
        raise DumpError(f"expected shape (N, {NUM_CLASSES}), got {logp.shape}")
    if not np.issubdtype(logp.dtype, np.floating):
        raise DumpError(f"expected floating-point log-probabilities, got {logp.dtype}")
    if not np.isfinite(logp).all():
        raise DumpError("log-probabilities contain NaN or infinity")
    exact = row_sum_error(logp)
    if len(exact) and exact.max() > SUM_TOLERANCE / 10:
        raise DumpError(f"rows are not log-probabilities: exp(row) sums differ from 1 by up to {exact.max():.3g}")

    out = logp.astype(np.float16)
    if not np.isfinite(out).all():
        raise DumpError("a log-probability is too negative for float16")
    for row in np.flatnonzero(row_sum_error(out) > SUM_TOLERANCE):
        out[row] = _fix_row(out[row])
    return out


def _fix_row(row: np.ndarray) -> np.ndarray:
    """Move values of one float16 row to neighbouring float16 numbers until exp(row) sums to 1 closely."""
    row = row.copy()
    for _ in range(4 * NUM_CLASSES):
        excess = float(np.exp(row.astype(np.float64)).sum() - 1.0)
        if abs(excess) <= SUM_TOLERANCE / 2:
            break
        candidates = np.nextafter(row, np.float16(-np.inf if excess > 0 else np.inf))
        after = excess + np.exp(candidates.astype(np.float64)) - np.exp(row.astype(np.float64))
        after = np.where(np.isfinite(candidates), np.abs(after), np.inf)
        best = int(np.argmin(after))  # the single move that brings the sum closest to 1
        if after[best] >= abs(excess):
            break
        row[best] = candidates[best]
    return row


def write_frame(root: Path, expert: str, sequence: int, frame: int, logp: np.ndarray,
                extras: dict[str, np.ndarray] | None = None) -> Path:
    """Store one frame's output. Refuses expert_train frames. The file appears only when complete."""
    splits.check_not_expert([splits.frame_id(sequence, frame)])
    return _store(root, expert, sequence, frame, to_fp16(logp), extras)


def write_stored(root: Path, expert: str, sequence: int, frame: int, logp: np.ndarray,
                 extras: dict[str, np.ndarray] | None = None) -> Path:
    """Write a frame that already has the stored form (float16), bit for bit.

    For outputs that come back from the outputs repo: they were rounded to float16
    when they were first written, and rounding them again must not change them.
    """
    splits.check_not_expert([splits.frame_id(sequence, frame)])
    logp = np.asarray(logp)
    problems = check_frame(logp, len(logp))["problems"]
    if problems:
        raise DumpError(f"{splits.frame_id(sequence, frame)}: " + "; ".join(problems))
    return _store(root, expert, sequence, frame, logp, extras)


def _store(root: Path, expert: str, sequence: int, frame: int, stored: np.ndarray,
           extras: dict[str, np.ndarray] | None) -> Path:
    path = frame_path(root, expert, sequence, frame)
    path.parent.mkdir(parents=True, exist_ok=True)
    for name, values in (extras or {}).items():
        values = np.asarray(values)
        if values.shape != (len(stored),):
            raise DumpError(f"extra '{name}' has shape {values.shape}, expected ({len(stored)},)")
        _save(frame_path(root, expert, sequence, frame, extra=name), values)
    _save(path, stored)  # last: its presence marks the frame as done
    return path


def _save(path: Path, array: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp")
    with open(temporary, "wb") as f:
        np.save(f, array)
    os.replace(temporary, path)


def read_frame(root: Path, expert: str, sequence: int, frame: int, extra: str | None = None,
               mmap: bool = False) -> np.ndarray:
    return np.load(frame_path(root, expert, sequence, frame, extra), mmap_mode="r" if mmap else None)


def check_frame(logp: np.ndarray, n_points: int, train_ids: np.ndarray | None = None, ignore: int = 255) -> dict:
    """The alignment checks of PLAN §5.3 and §13 for one frame.

    `train_ids` are the labels of the scan's points as train ids (ignore = unlabeled).
    Returns the measured values and a list of problems (empty = fine). Accuracy is
    only measured here; whether it is high enough is decided by the caller.
    """
    problems = []
    if logp.dtype != np.float16:
        problems.append(f"dtype is {logp.dtype}, not float16")
    if logp.ndim != 2 or logp.shape[1] != NUM_CLASSES:
        return {"problems": problems + [f"shape is {logp.shape}, not (N, {NUM_CLASSES})"], "rows": int(len(logp))}
    if len(logp) != n_points:
        problems.append(f"{len(logp)} rows but the scan has {n_points} points")
    finite = bool(np.isfinite(logp).all())
    if not finite:
        problems.append("contains NaN or infinity")
    worst = float(row_sum_error(logp).max()) if finite and len(logp) else float("nan")
    if finite and len(logp) and worst > SUM_TOLERANCE:
        problems.append(f"exp(row) sums differ from 1 by up to {worst:.3g} (allowed {SUM_TOLERANCE})")
    result = {"rows": int(len(logp)), "finite": finite, "max_row_sum_error": worst, "problems": problems}
    if train_ids is not None and len(train_ids) == len(logp):
        scored = train_ids != ignore
        result["scored_points"] = int(scored.sum())
        result["correct"] = int((np.argmax(logp[scored], axis=1) == train_ids[scored]).sum())
    return result
