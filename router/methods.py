"""Every method of docs/PLAN.md §8 whose output is a distribution, computed for one scan (§8, §9, §10 RQ4).

    baseline 1   spunet, cenet                       each expert's output as stored (T = 1)
    baseline 2   mean_prob-T1, mean_prob-Tk          mean of probabilities, at T = 1 and at the temperatures T_k
    baseline 3   mean_logprob-T1, mean_logprob-Tk    mean of log-probabilities, the same two
    baseline 4   class_weights                       class-wise static weights (fitted at T_k)
    baseline 5   global_weights                      global learned weights (fitted at T_k)
    baseline 6   stacking-seed0, 1, 2                the stored runs (router/runs/<name>/)
    baseline 6b  stacking_residual-seed0, 1, 2
    baseline 7   amvnet-seed0, 1, 2
    router       router-lambda1-tau1-seed0, 1, 2     the configuration fixed at Gate 2

20 methods, each seed apart. A method gives the log-probabilities of a scan's labelled
points, float64, in the order of the points, computed the way its stored scores were:
baselines 1 to 5 with router/fusion.py (float64), the learned ones with their stored
model through router/training.py (the same path as the scoring in scripts/_fusion_run.py).
The calibrators are fitted on these outputs on router_dev (scripts/fit_calibration.py);
the single evaluation on final_eval is to compute them the same way.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from eval import metrics
from protocol import dumps
from router import data, fusion, models, neighbours, runs, training

FIXED_VARIANTS = {"T1": "as-stored", "Tk": "temperatures"}   # key suffix -> folder of scripts/eval_fusion.py --store
TEMPERATURE_LABEL = {"as-stored": "T = 1", "temperatures": "T_k"}


@dataclass(frozen=True)
class Method:
    key: str                 # e.g. "mean_prob-T1", "stacking-seed0", "router-lambda1-tau1-seed2"
    label: str               # for the tables
    family: str              # "fixed", or the learned method of router/models.py
    name: str                # fixed: its name in scripts/eval_fusion.py; learned: the run name
    variant: str | None      # fixed: "as-stored" (T = 1) or "temperatures" (T_k); learned: None
    seed: int | None = None


def every_method(lambda_route: float, tau: float, seeds: tuple[int, ...] = runs.SEEDS) -> list[Method]:
    """The methods in the order of §8, the router last; the router's configuration is the one fixed at Gate 2."""
    out = [Method(expert, runs.FIXED[expert], "fixed", expert, "as-stored") for expert in dumps.EXPERTS]
    for name in ("mean_prob", "mean_logprob"):
        for suffix, variant in FIXED_VARIANTS.items():
            out.append(Method(f"{name}-{suffix}", f"{runs.FIXED[name]}, {TEMPERATURE_LABEL[variant]}", "fixed", name,
                              variant))
    out += [Method(name, runs.FIXED[name], "fixed", name, "temperatures") for name in ("class_weights", "global_weights")]
    for family, label in runs.LEARNED.items():
        out += [Method(f"{family}-seed{seed}", f"{label}, seed {seed}", family, f"{family}-seed{seed}", None, seed)
                for seed in seeds]
    for seed in seeds:
        name = runs.run_name(lambda_route, tau, seed)
        out.append(Method(name, f"router, lambda_route {lambda_route:g}, tau {tau:g}, seed {seed}", "router", name, None,
                          seed))
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Predictor:
    """One method's output for scans: `prepare(frame)` in the reading threads, then `log_prob(frame)`."""

    def __init__(self, method: Method, scale: list[float], device: str, *, weights=None, model=None,
                 standardiser: training.Standardiser | None = None):
        self.method, self.scale, self.device = method, list(scale), device
        self.weights, self.model, self.standardiser = weights, model, standardiser
        self.needs_neighbours = method.family == "amvnet"

    def prepare(self, frame: data.Frame) -> data.Frame:
        """What can be done before the GPU: baseline 7's disputed points and their neighbours."""
        if self.needs_neighbours:
            frame.neighbours = neighbours.of_frame(frame.xyz, frame.logps, self.scale)
        return frame

    def log_prob(self, frame: data.Frame) -> torch.Tensor:
        """ln p of the frame's labelled points, float64 (M, 19) on the device, in the order of the points."""
        keep = frame.target != metrics.IGNORE
        if self.method.family == "fixed":
            prob = fixed_probabilities(self.method.name, frame.logps, self.scale, self.weights)[keep]
            with np.errstate(divide="ignore"):
                return torch.from_numpy(np.log(prob)).to(self.device)
        points = training.labelled(training.points_of(frame, self.scale, self.standardiser, self.device))
        with torch.no_grad():
            return self.model.log_prob(points).to(torch.float64)


def fixed_probabilities(name: str, logps: list[np.ndarray], scale: list[float], weights: dict | None) -> np.ndarray:
    """Baselines 1 to 5 for every point of a frame, float64 (N, 19), exactly as scripts/eval_fusion.py scores them."""
    if name in dumps.EXPERTS:
        index = dumps.EXPERTS.index(name)
        return fusion.probabilities(logps[index], scale[index])
    if name == "mean_prob":
        return fusion.mean_of_probabilities(logps, scale)
    if name == "mean_logprob":
        return fusion.mean_of_log_probabilities(logps, scale)
    if weights is None:
        raise ValueError(f"{name} needs the weights of scripts/fit_weights.py")
    if name == "class_weights":
        return fusion.class_weighted(logps, [weights["class_weights"]["weights"][e] for e in dumps.EXPERTS], scale)
    if name == "global_weights":
        return fusion.globally_weighted(logps, [weights["global_weights"]["weights"][e] for e in dumps.EXPERTS], scale)
    raise ValueError(f"unknown method with fixed weights '{name}'")


def fixed(method: Method, temperatures: dict, weights: dict | None, device: str) -> Predictor:
    """Baselines 1 to 5: T = 1 for the variant "as-stored", the fitted T_k for "temperatures"."""
    scale = ([1.0] * len(dumps.EXPERTS) if method.variant == "as-stored"
             else [temperatures[expert] for expert in dumps.EXPERTS])
    return Predictor(method, scale, device, weights=weights)


def learned(method: Method, model_file: Path, report: dict, temperatures: dict, stats: dict, stats_sha256: str,
            sources: dict, device: str) -> tuple[Predictor | None, str | None]:
    """A stored run rebuilt from its model.pt and report.json, or (None, why it cannot be used here).

    The run must have been trained with the temperatures, the input statistics and the expert checkpoints in use,
    and with the plan's inputs (not an ablation of §10).
    """
    saved = torch.load(model_file, map_location="cpu", weights_only=False)
    recipe = report["recipe"]
    if saved.get("recipe_sha256") != report.get("recipe_sha256"):
        return None, f"{method.name}: model.pt and report.json belong to different recipes"
    if saved.get("method") != method.family or recipe.get("method") != method.family:
        return None, f"{method.name}: the stored run is of method {saved.get('method')}, expected {method.family}"
    if recipe.get("without") or recipe.get("unit_temperatures") or recipe.get("neighbourhood") or recipe.get("hidden"):
        return None, f"{method.name}: an ablation of PLAN §10, not a method of §8"
    if recipe.get("temperatures") != {expert: temperatures[expert] for expert in dumps.EXPERTS}:
        return None, f"{method.name} was trained at the temperatures {recipe.get('temperatures')}, the ones in use are {temperatures}"
    if recipe.get("feature_stats_sha256") != stats_sha256:
        return None, f"{method.name} was trained with other input statistics than the file in use"
    ours = {expert: sources[expert].get("checkpoint_sha256") for expert in dumps.EXPERTS}
    if recipe.get("expert_checkpoints") != ours:
        return None, f"{method.name} was trained on the outputs of other expert checkpoints"
    if report.get("sample_only") is not False:
        return None, f"{method.name} is a run on a sample, not a stored result"
    model = models.build(method.family)
    model.load_state_dict(saved["state_dict"], strict=True)
    model = model.to(device).eval()
    scale = [temperatures[expert] for expert in dumps.EXPERTS]
    return Predictor(method, scale, device, model=model,
                     standardiser=training.Standardiser.from_stats(stats, device)), None
