"""The sums of eval/metrics.py `Evaluator`, kept on the GPU, to score many methods in one pass (docs/PLAN.md §9).

final_eval scores 20 methods and 60 calibrated versions of them on every scan of
sequence 08; the numpy Evaluator would take hours for that. An Accumulator adds the
same sums with torch on the device: the confusion matrix of every range bin, and the
calibration sums (number of points, NLL, Brier, and points, confidence and correct
points per confidence bin), here kept per range bin as well. `evaluator()` hands them
to a metrics.Evaluator, so every metric is still computed by eval/metrics.py
(`summary()`); `calibration_by_bin()` gives ECE, NLL and Brier per range bin, with the
functions of eval/metrics.py. The confidence bins, the NLL clamp and the Brier score
follow `metrics.calibration_sums` operation for operation, in float64.

Only labelled points are passed in. Needs torch.
"""
from __future__ import annotations

import numpy as np
import torch

from eval import metrics


class Accumulator:
    def __init__(self, device: str | torch.device, config: dict | None = None, per_frame: bool = False):
        self.cfg = config or metrics.load_config()
        self.device = device
        self.classes, self.edges = self.cfg["num_classes"], list(self.cfg["range_bins"])
        self.bins, self.ece_bins, self.eps = len(self.edges) - 1, self.cfg["ece_bins"], self.cfg["nll_eps"]
        c, b, e = self.classes, self.bins, self.ece_bins

        def zeros(size: int, dtype) -> torch.Tensor:
            return torch.zeros(size, dtype=dtype, device=device)

        self.confusion = zeros(b * c * c, torch.int64)
        self.n, self.nll, self.brier = zeros(b, torch.int64), zeros(b, torch.float64), zeros(b, torch.float64)
        self.bin_n = zeros(b * e, torch.int64)
        self.bin_confidence, self.bin_correct = zeros(b * e, torch.float64), zeros(b * e, torch.float64)
        self.has_prob: bool | None = None
        self.frames = 0
        self.per_frame: list[np.ndarray] | None = [] if per_frame else None
        self.groups: list[int] = []

    @torch.no_grad()
    def add(self, target: torch.Tensor, range_bin: torch.Tensor, prob: torch.Tensor | None = None,
            pred: torch.Tensor | None = None, group: int = 0) -> None:
        """One frame's labelled points: `target` (M,) int64 class ids, `range_bin` (M,) int64, and either `prob`
        (M, C), the method's distribution, or `pred` (M,), its labels only (the oracle). `group`: the sequence."""
        if (prob is None) == (pred is None):
            raise ValueError("pass exactly one of prob and pred")
        if self.has_prob is not None and self.has_prob != (prob is not None):
            raise ValueError("an Accumulator takes either prob for every frame or pred for every frame")
        m, c = len(target), self.classes
        if target.shape != (m,) or range_bin.shape != (m,) or (m and (int(target.min()) < 0 or int(target.max()) >= c)):
            raise ValueError("target and range_bin must be (M,), with class ids of labelled points only")
        if prob is not None:
            prob = prob.to(torch.float64)
            if prob.shape != (m, c):
                raise ValueError(f"prob must be ({m}, {c}), got {tuple(prob.shape)}")
            pred = prob.argmax(dim=1)
        elif pred.shape != (m,):
            raise ValueError(f"pred must be ({m},), got {tuple(pred.shape)}")
        target, range_bin, pred = target.to(torch.int64), range_bin.to(torch.int64), pred.to(torch.int64)
        self.confusion += torch.bincount((range_bin * c + target) * c + pred, minlength=self.bins * c * c)
        if prob is not None:
            confidence = prob.max(dim=1).values
            correct = (pred == target).to(torch.float64)
            p_true = prob.gather(1, target.view(-1, 1)).squeeze(1)
            nll = -torch.log(torch.clamp_min(p_true, self.eps))
            brier = (prob**2).sum(dim=1) - 2 * p_true + 1
            cell = torch.clamp(torch.ceil(confidence * self.ece_bins).to(torch.int64) - 1, 0, self.ece_bins - 1)
            cell = range_bin * self.ece_bins + cell
            self.n += torch.bincount(range_bin, minlength=self.bins)
            self.nll += torch.bincount(range_bin, weights=nll, minlength=self.bins)
            self.brier += torch.bincount(range_bin, weights=brier, minlength=self.bins)
            size = self.bins * self.ece_bins
            self.bin_n += torch.bincount(cell, minlength=size)
            self.bin_confidence += torch.bincount(cell, weights=confidence, minlength=size)
            self.bin_correct += torch.bincount(cell, weights=correct, minlength=size)
        self.has_prob = prob is not None
        self.frames += 1
        if self.per_frame is not None:
            frame = torch.bincount(target * c + pred, minlength=c * c).reshape(c, c)
            self.per_frame.append(frame.to(torch.int32).cpu().numpy())
            self.groups.append(group)

    def _sums(self, index=slice(None)) -> dict:
        """The calibration sums of metrics.calibration_sums, over the range bins in `index`."""
        e = self.ece_bins
        cells = lambda values: values.reshape(self.bins, e)[index].reshape(-1, e).sum(dim=0).cpu().numpy()  # noqa: E731
        return {"n": int(self.n[index].sum()), "nll": float(self.nll[index].sum()), "brier": float(self.brier[index].sum()),
                "bin_n": cells(self.bin_n).astype(np.int64), "bin_confidence": cells(self.bin_confidence),
                "bin_correct": cells(self.bin_correct)}

    def evaluator(self) -> metrics.Evaluator:
        """A metrics.Evaluator holding these sums: its summary() is the result."""
        out = metrics.Evaluator(self.cfg, per_frame=self.per_frame is not None)
        c = self.classes
        out.confusion = self.confusion.reshape(self.bins, c, c).cpu().numpy().astype(np.int64)
        if self.has_prob:
            out.calibration = self._sums()
        out.has_prob, out.frames = self.has_prob, self.frames
        if self.per_frame is not None:
            out.per_frame, out.groups = list(self.per_frame), list(self.groups)
        return out

    def calibration_by_bin(self) -> list[dict]:
        """ECE, NLL and Brier of every range bin (None where a bin has no point)."""
        out = []
        for b in range(self.bins):
            sums = self._sums(slice(b, b + 1))
            high = self.edges[b + 1]
            row = {"from_m": self.edges[b], "to_m": None if np.isinf(high) else high, "points": sums["n"]}
            row.update({name: (getattr(metrics, name)(sums) if sums["n"] else None) for name in ("ece", "nll", "brier")})
            out.append(row)
        return out
