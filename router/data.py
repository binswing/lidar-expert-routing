"""Everything the router side knows about one scan, read from disk (docs/PLAN.md §5.3, §7).

A scan's points (KITTI .bin), its labels, and both experts' stored outputs, all
with one row per point in the order of the .bin file. Needs no torch.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eval import metrics
from protocol import compact, dumps, splits


@dataclass
class Frame:
    sequence: int
    frame: int
    xyz: np.ndarray          # float32 (N, 3), metres
    intensity: np.ndarray    # float32 (N,), the scan's remission value
    target: np.ndarray       # uint8 (N,), train ids 0..18; 255 = unlabeled
    logps: list[np.ndarray]  # per expert in the order of dumps.EXPERTS: float16 (N, 19), as stored
    lost_pixel: np.ndarray   # bool (N,), from the range expert
    neighbours: object = None   # router/neighbours.py: Neighbours, for baseline 7 only; set after reading
    neighbourhood: object = None   # int32 (N, 15): every point's nearest other points, for the neighbourhood ablation only

    @property
    def name(self) -> str:
        return splits.frame_id(self.sequence, self.frame)


def load_frame(dump_root: Path, data_root: Path, sequence: int, frame: int) -> Frame:
    """Read one router-side frame. Raises if the files do not describe the same number of points."""
    splits.check_not_expert([splits.frame_id(sequence, frame)])
    scan_file = dumps.scan_path(data_root, sequence, frame)
    label_file = Path(str(scan_file).replace("velodyne", "labels")).with_suffix(".label")
    points = np.fromfile(scan_file, dtype="<f4").reshape(-1, 4)
    target = metrics.train_ids(compact.map_labels(np.fromfile(label_file, dtype="<u4")))
    logps = [dumps.read_frame(dump_root, expert, sequence, frame) for expert in dumps.EXPERTS]
    lost_pixel = dumps.read_frame(dump_root, "cenet", sequence, frame, extra="lost_pixel")
    counts = [len(target), *(len(logp) for logp in logps), len(lost_pixel)]
    if any(count != len(points) for count in counts):
        raise dumps.DumpError(f"{splits.frame_id(sequence, frame)}: the scan has {len(points)} points, but labels, "
                              f"expert outputs and lost_pixel have {counts} rows")
    return Frame(sequence, frame, points[:, :3], points[:, 3], target, logps, lost_pixel.astype(bool))


def read_ahead(names: list[str], load, workers: int = 8, ahead: int = 16):
    """Yield load(name) for every name, in order, reading up to `ahead` items in advance with `workers` threads.

    Reading files releases Python's lock, so threads read in parallel. At most `ahead`
    loaded items wait in memory, however slowly they are consumed.
    """
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        waiting, rest = deque(), iter(names)
        for name in rest:
            waiting.append(pool.submit(load, name))
            if len(waiting) >= max(1, ahead):
                break
        while waiting:
            item = waiting.popleft().result()
            following = next(rest, None)
            if following is not None:
                waiting.append(pool.submit(load, following))
            yield item
