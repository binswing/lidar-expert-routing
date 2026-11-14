"""The range-image expert: CENet with this project's changes (docs/PLAN.md §5.2).

CENet unrolls a scan into a 64-row image, one pixel per laser direction, and segments
that image with a 2D network. Upstream code is changed only by experts/cenet.patch
(deprecated names, optional imports, validation made optional, resume). Every other
difference from upstream is made here, on top of the unchanged upstream config
files. Nothing here imports CENet at module level; call experts.upstream.use("cenet")
first.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from experts import upstream
from protocol import class_weights, splits

ROLE = "expert_train"
SEED = 1024  # upstream's fixed seed (train.py)
DATA_CONFIG = "config/labels/semantic-kitti.yaml"
UPSTREAM_SPLIT = {"train": [0, 1, 2, 3, 4, 5, 6, 7, 9, 10], "valid": [8],
                  "test": [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]}
NUM_OUTPUTS = 20  # the network's classes: 0 = unlabeled (never a target), 1..19 = the classes


@dataclass(frozen=True)
class Stage:
    number: int
    config: str   # upstream arch config
    width: int    # image width in pixels; the height is always 64
    epochs: int


# upstream's three-stage curriculum (kitti.sh): each stage starts from the weights of the one before
STAGES = (
    Stage(1, "config/arch/senet-512.yml", 512, 100),
    Stage(2, "config/arch/senet-1024p.yml", 1024, 30),
    Stage(3, "config/arch/senet-2048p.yml", 2048, 30),
)


def stage_epochs(epochs: tuple[int, ...] | None = None) -> tuple[int, ...]:
    return tuple(epochs) if epochs else tuple(s.epochs for s in STAGES)


def locate(done: int, epochs: tuple[int, ...]) -> tuple[int, int]:
    """(index of the stage that epoch number `done` + 1 belongs to, epochs already done in that stage)."""
    for index, length in enumerate(epochs):
        if done < length:
            return index, done
        done -= length
    raise ValueError("all stages are finished")


def build_data_config(folder: Path) -> dict:
    """Upstream's label config with our split and with class shares fitted on expert_train."""
    data = yaml.safe_load((Path(folder) / DATA_CONFIG).read_text(encoding="utf-8"))
    assert data["split"] == UPSTREAM_SPLIT, f"the upstream split changed: {data['split']}"
    # item 1: train on expert_train only; no validation and no test sequences at all
    data["split"] = {"train": list(splits.sequences(ROLE)), "valid": [], "test": []}
    # item 2: the class shares behind the loss weights 1 / (share + 0.001), refitted on expert_train
    data["content"] = class_weights.content(ROLE)
    return data


def build_arch_config(folder: Path, stage: Stage, *, epochs: int | None = None, batch_size: int | None = None,
                      workers: int | None = None) -> dict:
    """Upstream's config of one stage. `epochs`, `batch_size`, `workers`: None keeps upstream's value."""
    arch = yaml.safe_load((Path(folder) / stage.config).read_text(encoding="utf-8"))
    train, sensor = arch["train"], arch["dataset"]["sensor"]
    assert (train["max_epochs"], sensor["img_prop"]["width"], sensor["img_prop"]["height"]) == (stage.epochs, stage.width, 64), \
        f"the upstream config of stage {stage.number} changed"
    assert (train["pipeline"], train["act"], train["batch_size"]) == ("res", "Hardswish", 6)
    train["show_scans"] = False   # debug images of the predictions; they need OpenCV and are not used
    train["save_scans"] = False
    if epochs is not None:
        train["max_epochs"] = epochs
    if batch_size is not None:
        train["batch_size"] = batch_size
    if workers is not None:
        train["workers"] = workers
    return arch


def recipe(epochs: tuple[int, ...] | None = None, batch_size: int = 6, seed: int = SEED) -> dict:
    """Everything that decides what a training run computes (see experts/spunet.py)."""
    spec = upstream.UPSTREAM["cenet"]
    return {
        "expert": "cenet", "upstream_commit": spec["commit"], "patch_sha256": upstream.patch_sha("cenet"),
        "stage_configs": [s.config for s in STAGES], "stage_epochs": list(stage_epochs(epochs)),
        "role": ROLE, "batch_size": batch_size, "seed": seed,
        "content": {str(k): round(v, 9) for k, v in class_weights.content(ROLE).items()},
    }


def recipe_sha(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def seed_everything(seed: int) -> None:
    """What upstream's train.py does before it builds the trainer."""
    import os
    import random

    import numpy as np
    import torch

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(arch: dict):
    """The network as upstream's trainer builds it (pipeline "res": ResNet-34 style, Hardswish activations)."""
    from modules.network.ResNet import ResNet_34
    from torch import nn

    assert arch["train"]["pipeline"] == "res" and arch["train"]["act"] == "Hardswish"
    model = ResNet_34(NUM_OUTPUTS, arch["train"]["aux_loss"])

    def swap(module):  # upstream: convert_relu_to_softplus(model, nn.Hardswish())
        for name, child in module.named_children():
            if isinstance(child, nn.LeakyReLU):
                setattr(module, name, nn.Hardswish())
            else:
                swap(child)

    swap(model)
    return model


# ---------------------------------------------------------------- per-point outputs (PLAN §5.2 items 4-6)

def gaussian_weights(search: int, sigma: float):
    """1 - (normalised Gaussian over the search window), flattened row by row: upstream's inv_gauss_k."""
    import torch

    axis = torch.arange(search, dtype=torch.float32)
    x = axis.repeat(search).view(search, search)
    y = x.t()
    mean, variance = (search - 1) / 2.0, sigma ** 2.0
    kernel = (1.0 / (2.0 * math.pi * variance)) * torch.exp(-((x - mean) ** 2 + (y - mean) ** 2) / (2 * variance))
    return (1 - kernel / kernel.sum()).reshape(-1)


def soft_knn(prob, proj_range, unproj_range, px, py, *, knn: int = 7, search: int = 7, sigma: float = 1.0,
             cutoff: float = 2.0):
    """A class distribution for every point, from the network's per-pixel distributions.

    prob          (C, H, W)  class probabilities of the range image, class 0 = unlabeled
    proj_range    (H, W)     range stored in each pixel (the closest point that fell into it), -1 = empty
    unproj_range  (N,)       range of every point
    px, py        (N,)       pixel of every point
    returns       (N, C - 1) probabilities over classes 1..C-1, in point order

    The neighbours are chosen exactly as upstream's KNN post-processing chooses them
    (postproc/KNN.py): the `search` x `search` window around the point's pixel, the centre
    replaced by the point's own range, range differences weighted by 1 - Gaussian, the
    `knn` smallest kept, and those above `cutoff` dropped. Upstream then lets the kept
    pixels vote with their most likely class. Here their distributions are averaged
    instead, so two points in one pixel can get different outputs. Class 0 is left out,
    as in upstream's vote, and the rest is renormalised.
    """
    import torch
    import torch.nn.functional as F

    classes, height, width = prob.shape
    pad = (search - 1) // 2
    pixel = py * width + px

    window = F.unfold(proj_range[None, None, ...], kernel_size=(search, search), padding=(pad, pad))
    ranges = window[:, :, pixel]                                  # (1, search², N); zero outside the image
    ranges[ranges < 0] = float("inf")                             # empty pixels are never neighbours
    ranges[:, (search * search - 1) // 2, :] = unproj_range       # the centre is the point itself
    distance = torch.abs(ranges - unproj_range) * gaussian_weights(search, sigma).to(ranges).view(1, -1, 1)
    knn_distance, knn_index = distance.topk(knn, dim=1, largest=False, sorted=False)
    knn_distance, knn_index = knn_distance[0], knn_index[0]        # (knn, N)

    row = py[None, :] + knn_index // search - pad
    column = px[None, :] + knn_index % search - pad
    usable = (knn_distance <= cutoff) & (row >= 0) & (row < height) & (column >= 0) & (column < width)
    neighbour = row.clamp(0, height - 1) * width + column.clamp(0, width - 1)
    picked = prob.reshape(classes, -1)[:, neighbour]              # (C, knn, N)
    mass = (picked * usable[None].to(prob.dtype)).sum(dim=1)[1:]  # (C - 1, N): class 0 left out
    mass = mass.clamp_min(1e-30)  # keeps the logarithm finite; a row with no mass at all becomes uniform
    return (mass / mass.sum(dim=0, keepdim=True)).t()


def lost_pixels(proj_range, unproj_range, px, py):
    """True for points whose pixel holds a closer point (PLAN §5.2 item 5): the network never saw them."""
    return proj_range[py, px] < unproj_range


def point_outputs(model, item, knn_params: dict, device: str = "cuda"):
    """Per-point outputs for one item of upstream's dataset (not batched).

    `knn_params` are upstream's post-processing settings (arch config, post.KNN.params).
    Returns float32 log-probabilities (N, 19) in scan order and the lost-pixel flags (N,).
    Full precision, one forward pass, no augmentation.
    """
    import torch

    proj, _, _, _, _, _, p_x, p_y, proj_range, unproj_range, _, _, _, _, n_points = item
    n_points = int(n_points)
    p_x, p_y = p_x[:n_points].to(device), p_y[:n_points].to(device)
    proj_range, unproj_range = proj_range.to(device), unproj_range[:n_points].to(device)
    with torch.no_grad():
        output = model(proj[None].to(device))
        prob = (output[0] if isinstance(output, (list, tuple)) else output)[0].float()   # (20, H, W)
        knn = soft_knn(prob, proj_range, unproj_range, p_x, p_y, **knn_params)
        logp = torch.log(knn)
        lost = lost_pixels(proj_range, unproj_range, p_x, p_y)
    return logp.cpu().numpy(), lost.cpu().numpy()
