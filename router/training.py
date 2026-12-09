"""Training and prediction for the learned fusion models (docs/PLAN.md §7 "Training", §8).

One step takes a few whole scans. Each scan contributes its loss over its labelled
points; the step's loss is the mean over its scans. The loss of a scan is an
"objective": L_seg alone for the stacking baselines, L_seg plus the routing and the
balance term for the router (router/losses.py). AdamW, a cosine learning-rate
schedule from the first step to the last, and the model of the last step is kept.
"""
from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from eval import metrics
from router import data, features, losses

PART_LABELS = {"cross_entropy": "cross-entropy", "lovasz": "Lovasz", "route": "route", "balance": "balance"}


@functools.lru_cache(maxsize=1)
def range_edges() -> tuple[float, ...]:
    """The edges of the range bins in metres (configs/metrics.yaml): 0, 10, 20, 30, 40, inf."""
    return tuple(metrics.load_config()["range_bins"])


@dataclass
class Standardiser:
    """The means and standard deviations of router_train (scripts/fit_feature_stats.py), ready for a device.
    The neighbourhood ablation adds those of its 76 inputs (scripts/fit_neighbourhood_stats.py)."""
    inputs_mean: torch.Tensor
    inputs_std: torch.Tensor
    log_q_mean: torch.Tensor
    log_q_std: torch.Tensor
    context_mean: torch.Tensor | None = None
    context_std: torch.Tensor | None = None

    @classmethod
    def from_stats(cls, stats: dict, device: str, context_stats: dict | None = None) -> "Standardiser":
        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)
        out = cls(tensor(stats["mean"]), tensor(stats["std"]), tensor(stats["log_q"]["mean"]), tensor(stats["log_q"]["std"]))
        if context_stats is not None:
            out.context_mean, out.context_std = tensor(context_stats["mean"]), tensor(context_stats["std"])
        return out


@dataclass
class Points:
    """What a model reads for the points of one scan, on the device. Row i of every tensor is the same point."""
    x: torch.Tensor        # (N, 51) the standardised log-probabilities of both experts, then the standardised inputs
    base: torch.Tensor     # (N, 19) mean_k ln q_k
    target: torch.Tensor   # (N,) int64 train ids; 255 = unlabeled
    log_q: torch.Tensor | None = None       # (N, K, 19) ln q_k of every expert at its temperature, not standardised
    range_bin: torch.Tensor | None = None   # (N,) int64, the range bin of the point (see range_edges)
    # baseline 7 only: which points are disputed, and the head's inputs for those points, in the order of the points
    head: torch.Tensor | None = None             # (N,) bool
    head_input: torch.Tensor | None = None       # (H, 42) both q_k, xyz / 10 m, intensity
    neighbour_input: torch.Tensor | None = None  # (H, k, 41) both q_k of each neighbour, its offset from the point in m
    # the neighbourhood ablation only: the 76 standardised neighbourhood inputs (router/features.py `context`)
    context: torch.Tensor | None = None          # (N, 76)

    @property
    def inputs(self) -> torch.Tensor:
        """(N, 13) the standardised router inputs: the last columns of x."""
        return self.x[:, -len(features.NAMES):]


def points_of(frame: data.Frame, temperatures: list[float], standardiser: Standardiser, device: str) -> Points:
    """Every point of a frame as a model reads it. The density input needs all points, so nothing is dropped here."""
    log_q = features.tempered([torch.from_numpy(logp).to(device) for logp in frame.logps], temperatures)
    xyz = torch.from_numpy(frame.xyz).to(device)
    inputs = features.compute(log_q, xyz, torch.from_numpy(frame.intensity).to(device),
                              torch.from_numpy(frame.lost_pixel).to(device))
    x = torch.cat([features.standardise(features.log_q_table(log_q), standardiser.log_q_mean, standardiser.log_q_std),
                   features.standardise(inputs, standardiser.inputs_mean, standardiser.inputs_std)], dim=1)
    target = torch.from_numpy(frame.target.astype(np.int64)).to(device)
    points = Points(x, torch.stack(log_q).mean(dim=0), target, torch.stack(log_q, dim=1),
                    features.range_bin(xyz, list(range_edges())))
    if frame.neighbourhood is not None:
        if standardiser.context_mean is None:
            raise ValueError("the neighbourhood inputs need their statistics (scripts/fit_neighbourhood_stats.py)")
        index = torch.from_numpy(np.asarray(frame.neighbourhood)).to(device)
        points.context = features.standardise(features.context(log_q, index), standardiser.context_mean,
                                              standardiser.context_std)
    if frame.neighbours is not None:
        add_head_inputs(points, frame.neighbours, xyz, torch.from_numpy(frame.intensity).to(device))
    return points


XYZ_SCALE = 10.0   # metres per unit of the head's xyz input


def add_head_inputs(points: Points, neighbours, xyz: torch.Tensor, intensity: torch.Tensor) -> None:
    """Fill in the inputs of baseline 7's head for the disputed points (router/neighbours.py: Neighbours)."""
    rows = torch.from_numpy(np.asarray(neighbours.rows, dtype=np.int64)).to(xyz.device)
    index = torch.from_numpy(np.asarray(neighbours.index, dtype=np.int64)).to(xyz.device)
    if len(rows) > 1 and not bool((rows[1:] > rows[:-1]).all()):
        raise ValueError("the disputed points must be given in increasing order of their index")
    q = torch.exp(points.log_q)                                            # (N, K, 19)
    head = torch.zeros(len(points.target), dtype=torch.bool, device=xyz.device)
    head[rows] = True
    point_input = torch.cat([q[rows].flatten(1), xyz[rows] / XYZ_SCALE, intensity[rows].unsqueeze(1)], dim=1)
    neighbour_input = torch.cat([q[index].flatten(2), xyz[index] - xyz[rows].unsqueeze(1)], dim=2)
    points.head, points.head_input, points.neighbour_input = head, point_input.float(), neighbour_input.float()


def labelled(points: Points, ignore: int = 255) -> Points:
    keep = points.target != ignore
    out = Points(points.x[keep], points.base[keep], points.target[keep],
                 None if points.log_q is None else points.log_q[keep],
                 None if points.range_bin is None else points.range_bin[keep],
                 context=None if points.context is None else points.context[keep])
    if points.head is not None:
        among_head = keep[points.head]          # the disputed points that are labelled, in the order of the points
        out.head, out.head_input, out.neighbour_input = (points.head[keep], points.head_input[among_head],
                                                         points.neighbour_input[among_head])
    return out


def segmentation_objective(class_weights: torch.Tensor):
    """L_seg alone, the loss of the stacking baselines. Returns objective(model, points) -> (loss, its parts)."""
    def objective(model, points: Points):
        return losses.segmentation_loss(model.log_prob(points), points.target, class_weights)
    return objective


def router_objective(class_weights: torch.Tensor, *, lambda_route: float, tau: float, lambda_balance: float,
                     h_floor: float, bins: int | None = None):
    """L_seg + lambda_route * L_route + lambda_balance * L_bal, the loss of the router (PLAN §7).

    The parts are returned unweighted, so a logged "route" or "balance" is the term itself.
    """
    bins = len(range_edges()) - 1 if bins is None else bins

    def objective(model, points: Points):
        log_w = model.log_weights(model.read(points))
        loss, parts = losses.segmentation_loss(model.mix(log_w, points.log_q), points.target, class_weights)
        route = losses.routing_loss(log_w, points.log_q, points.target, tau)
        balance = losses.balance_loss(log_w, points.range_bin, bins, h_floor)
        return (loss + lambda_route * route + lambda_balance * balance,
                {**parts, "route": float(route.detach()), "balance": float(balance.detach())})
    return objective


class TooLong(RuntimeError):
    """The projected training time is above the allowed limit."""


def train(model: torch.nn.Module, names: list[str], load, to_points, objective, *, epochs: int,
          frames_per_step: int, learning_rate: float, weight_decay: float, seed: int, workers: int = 8,
          warmup_steps: int = 20, probe_steps: int = 50, max_minutes: float | None = None, log=print) -> list[dict]:
    """Train `model` in place on the frames `names`; returns one record per epoch.

    `load(name)` reads a frame (in worker threads); `to_points(frame)` puts it on the device;
    `objective(model, points)` gives the loss of one scan's labelled points and its parts.
    The order of the frames is drawn anew for every epoch from `seed`. After `probe_steps`
    steps the time for the whole schedule is projected from the time per step of the
    steps after the first `warmup_steps` (the first steps of a process are slow: the
    readers start, the GPU warms up) and printed; if it is above `max_minutes`,
    TooLong is raised and the model must not be used. A schedule shorter than
    `probe_steps` is timed over all its steps, at its last step.
    """
    steps_per_epoch = math.ceil(len(names) / frames_per_step)
    total_steps = epochs * steps_per_epoch
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    generator = torch.Generator().manual_seed(seed)
    history, step, started = [], 0, time.time()
    warm = started if warmup_steps <= 0 else None   # the time when the warm-up steps ended
    model.train()
    for epoch in range(1, epochs + 1):
        order = [names[i] for i in torch.randperm(len(names), generator=generator).tolist()]
        sums = {"loss": 0.0}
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
                loss, parts = objective(model, points)
                total = loss if total is None else total + loss
                sums["loss"] += float(loss.detach())
                for key, value in parts.items():
                    sums[key] = sums.get(key, 0.0) + value
            frames_done += len(batch)
            if total is not None and total.requires_grad:   # baseline 7: a step may hold no disputed labelled point
                optimizer.zero_grad()
                (total / len(batch)).backward()
                optimizer.step()
            scheduler.step()
            step += 1
            batch = []
            if step == warmup_steps:
                warm = time.time()
            if step == probe_steps or (step == total_steps and total_steps < probe_steps):
                now = time.time()
                first = warmup_steps + 1 if step == probe_steps and warm is not None and probe_steps > warmup_steps else 1
                per_step = (now - (warm if first > 1 else started)) / (step - first + 1)
                projected = (now - started + per_step * (total_steps - step)) / 60
                log(f"  timing over steps {first} to {step}: {per_step:.3f} s per step, so about {projected:.0f} min for "
                    f"all {total_steps} steps" + (f" (limit {max_minutes:.0f} min)" if max_minutes else ""))
                if max_minutes is not None and projected > max_minutes:
                    raise TooLong(f"projected {projected:.0f} min for {total_steps} steps, above the limit of "
                                  f"{max_minutes:.0f} min")
        record = {"epoch": epoch, "frames": frames_done, **{key: value / max(frames_done, 1) for key, value in sums.items()},
                  "learning_rate_at_end": scheduler.get_last_lr()[0], "seconds": round(time.time() - epoch_started, 1)}
        history.append(record)
        detail = ", ".join(f"{PART_LABELS.get(key, key)} {record[key]:.4f}" for key in sums if key != "loss")
        log(f"  epoch {epoch}/{epochs}: loss {record['loss']:.4f} ({detail}), {record['seconds']:.0f} s")
    model.eval()
    return history


@torch.no_grad()
def predict(model: torch.nn.Module, points: Points) -> torch.Tensor:
    """The model's class distribution for every row of `points`, float64 (N, 19) on the CPU."""
    model.eval()
    return torch.exp(model.log_prob(points).to(torch.float64)).cpu()
