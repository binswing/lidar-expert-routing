"""Training and prediction for the learned fusion models (docs/PLAN.md §7 "Training", §8).

One step takes a few whole scans. Each scan contributes L_seg (router/losses.py) over
its labelled points; the step's loss is the mean over its scans. AdamW, a cosine
learning-rate schedule from the first step to the last, and the model of the last
step is kept.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from router import data, features, losses


@dataclass
class Standardiser:
    """The means and standard deviations of router_train (scripts/fit_feature_stats.py), ready for a device."""
    inputs_mean: torch.Tensor
    inputs_std: torch.Tensor
    log_q_mean: torch.Tensor
    log_q_std: torch.Tensor

    @classmethod
    def from_stats(cls, stats: dict, device: str) -> "Standardiser":
        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)
        return cls(tensor(stats["mean"]), tensor(stats["std"]), tensor(stats["log_q"]["mean"]), tensor(stats["log_q"]["std"]))


@dataclass
class Points:
    """What a model reads for the points of one scan, on the device. Row i of every tensor is the same point."""
    x: torch.Tensor        # (N, 51) the standardised log-probabilities of both experts, then the standardised inputs
    base: torch.Tensor     # (N, 19) mean_k ln q_k
    target: torch.Tensor   # (N,) int64 train ids; 255 = unlabeled


def points_of(frame: data.Frame, temperatures: list[float], standardiser: Standardiser, device: str) -> Points:
    """Every point of a frame as a model reads it. The density input needs all points, so nothing is dropped here."""
    log_q = features.tempered([torch.from_numpy(logp).to(device) for logp in frame.logps], temperatures)
    inputs = features.compute(log_q, torch.from_numpy(frame.xyz).to(device), torch.from_numpy(frame.intensity).to(device),
                              torch.from_numpy(frame.lost_pixel).to(device))
    x = torch.cat([features.standardise(features.log_q_table(log_q), standardiser.log_q_mean, standardiser.log_q_std),
                   features.standardise(inputs, standardiser.inputs_mean, standardiser.inputs_std)], dim=1)
    target = torch.from_numpy(frame.target.astype(np.int64)).to(device)
    return Points(x, torch.stack(log_q).mean(dim=0), target)


def labelled(points: Points, ignore: int = 255) -> Points:
    keep = points.target != ignore
    return Points(points.x[keep], points.base[keep], points.target[keep])


class TooLong(RuntimeError):
    """The projected training time is above the allowed limit."""


def train(model: torch.nn.Module, names: list[str], load, to_points, class_weights: torch.Tensor, *, epochs: int,
          frames_per_step: int, learning_rate: float, weight_decay: float, seed: int, workers: int = 8,
          probe_steps: int = 30, max_minutes: float | None = None, log=print) -> list[dict]:
    """Train `model` in place on the frames `names`; returns one record per epoch.

    `load(name)` reads a frame (in worker threads); `to_points(frame)` puts it on the device.
    The order of the frames is drawn anew for every epoch from `seed`. After `probe_steps`
    steps the time for the whole schedule is projected and printed; if it is above
    `max_minutes`, TooLong is raised and the model must not be used.
    """
    steps_per_epoch = math.ceil(len(names) / frames_per_step)
    total_steps = epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    generator = torch.Generator().manual_seed(seed)
    history, step, started = [], 0, time.time()
    model.train()
    for epoch in range(1, epochs + 1):
        order = [names[i] for i in torch.randperm(len(names), generator=generator).tolist()]
        sums = {"loss": 0.0, "cross_entropy": 0.0, "lovasz": 0.0}
        frames_done, epoch_started = 0, time.time()
        batch: list[data.Frame] = []
        for frame in data.read_ahead(order, load, workers=workers, ahead=4 * frames_per_step):
            batch.append(frame)
            if len(batch) < frames_per_step and frames_done + len(batch) < len(order):
                continue
            total = None
            for item in batch:
                points = labelled(to_points(item))
                if len(points.target) == 0:
                    continue
                loss, parts = losses.segmentation_loss(model(points.x, points.base), points.target, class_weights)
                total = loss if total is None else total + loss
                sums["loss"] += float(loss.detach())
                sums["cross_entropy"] += parts["cross_entropy"]
                sums["lovasz"] += parts["lovasz"]
            frames_done += len(batch)
            if total is not None:
                optimizer.zero_grad()
                (total / len(batch)).backward()
                optimizer.step()
            scheduler.step()
            step += 1
            batch = []
            if step == probe_steps or (step == total_steps and total_steps < probe_steps):
                per_step = (time.time() - started) / step
                projected = per_step * total_steps / 60
                log(f"  timing after {step} steps: {per_step:.3f} s per step, so about {projected:.0f} min for all "
                    f"{total_steps} steps" + (f" (limit {max_minutes:.0f} min)" if max_minutes else ""))
                if max_minutes is not None and projected > max_minutes:
                    raise TooLong(f"projected {projected:.0f} min for {total_steps} steps, above the limit of "
                                  f"{max_minutes:.0f} min")
        record = {"epoch": epoch, "frames": frames_done, **{key: value / max(frames_done, 1) for key, value in sums.items()},
                  "learning_rate_at_end": scheduler.get_last_lr()[0], "seconds": round(time.time() - epoch_started, 1)}
        history.append(record)
        log(f"  epoch {epoch}/{epochs}: loss {record['loss']:.4f} (cross-entropy {record['cross_entropy']:.4f}, "
            f"Lovasz {record['lovasz']:.4f}), {record['seconds']:.0f} s")
    model.eval()
    return history


@torch.no_grad()
def predict(model: torch.nn.Module, points: Points) -> torch.Tensor:
    """The model's class distribution for every row of `points`, float64 (N, 19) on the CPU."""
    model.eval()
    return torch.exp(model(points.x, points.base).to(torch.float64)).cpu()
