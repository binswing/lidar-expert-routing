"""Day-1 check (e): do the libraries work on the molab GPU, and does Pointcept import?

Steps, each reported as PASS or FAIL (a failure does not stop the later steps):

  1. torch sees the GPU
  2. every package on the training path imports
  3. spconv (sparse 3D convolution) runs forward and backward on the GPU, with and without AMP
  4. Pointcept: clone the pinned commit and apply experts/pointcept.patch
  5. the patched Pointcept imports (models, datasets, trainer); no evaluator hook is registered
  6. our scatter_min replacement matches a slow reference
  7. rehearsal: the upstream SpUNet config and its training transforms run a few
     training steps on synthetic scans (this is NOT the timing run; the data is fake)

    python scripts/molab/check_install.py

Writes results/day1/install_check.json.
"""
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts._common import results_dir, write_json  # noqa: E402

POINTCEPT_URL = "https://github.com/Pointcept/Pointcept.git"
POINTCEPT_COMMIT = "77f87abe69bf098ebccf3e9b08400963954af6ac"  # upstream main, 2 Nov 2026
PATCH = REPO / "experts" / "pointcept.patch"
CONFIG = "configs/semantic_kitti/semseg-spunet-v1m1-0-base.py"
MODULES = ["numpy", "scipy", "PIL", "yaml", "torchvision", "spconv", "torch_geometric", "timm", "addict",
           "yapf", "termcolor", "tensorboardX", "wandb", "packaging", "huggingface_hub", "fsspec", "aiohttp"]

RESULTS: list[dict] = []


def step(name: str):
    """Decorator: run a check, record PASS/FAIL with its detail, never raise."""
    def wrap(fn):
        def run(*args, **kwargs):
            start = time.time()
            try:
                detail = fn(*args, **kwargs)
                RESULTS.append({"step": name, "ok": True, "detail": detail})
                print(f"[PASS] {name}: {detail}  ({time.time() - start:.1f} s)", flush=True)
                return True
            except Exception:
                tb = traceback.format_exc()
                RESULTS.append({"step": name, "ok": False, "detail": tb})
                print(f"[FAIL] {name}\n{tb}", flush=True)
                return False
        return run
    return wrap


def git(*args: str, cwd: Path) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{out.stdout}{out.stderr}")
    return out.stdout.strip()


@step("1 torch and GPU")
def check_torch():
    import torch

    assert torch.cuda.is_available(), "torch does not see a GPU"
    capability = "sm_%d%d" % torch.cuda.get_device_capability(0)
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    x = torch.randn(4096, 4096, device="cuda")
    assert torch.isfinite((x @ x).sum()), "GPU matmul gave a non-finite result"
    return f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}, {capability}, {memory:.0f} GiB"


@step("2 package imports")
def check_imports():
    versions, missing = {}, []
    for name in MODULES:
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", "ok")
        except Exception as err:
            missing.append(f"{name} ({type(err).__name__}: {err})")
    if missing:
        raise RuntimeError(f"cannot import: {missing}; imported fine: {versions}")
    return str(versions)


def spconv_once(amp: bool) -> float:
    import spconv.pytorch as spconv
    import torch
    from torch import nn

    torch.manual_seed(0)
    net = spconv.SparseSequential(
        spconv.SubMConv3d(4, 16, 3, padding=1, bias=False, indice_key="s1"), nn.BatchNorm1d(16), nn.ReLU(),
        spconv.SparseConv3d(16, 32, 2, stride=2, bias=False, indice_key="d1"), nn.BatchNorm1d(32), nn.ReLU(),
        spconv.SubMConv3d(32, 32, 3, padding=1, bias=False, indice_key="s2"), nn.BatchNorm1d(32), nn.ReLU(),
        spconv.SparseInverseConv3d(32, 16, 2, indice_key="d1", bias=False),
    ).cuda()
    coords = torch.unique(torch.randint(0, 200, (60000, 3), device="cuda"), dim=0)
    indices = torch.cat([torch.zeros(len(coords), 1, device="cuda", dtype=torch.long), coords], dim=1).int()
    feats = torch.randn(len(coords), 4, device="cuda")
    with torch.autocast("cuda", enabled=amp):
        out = net(spconv.SparseConvTensor(feats, indices, [200, 200, 200], 1))
        loss = out.features.float().pow(2).mean()
    loss.backward()
    grads = [p.grad for p in net.parameters()]
    assert out.features.shape == (len(coords), 16), out.features.shape
    assert torch.isfinite(loss) and all(g is not None and torch.isfinite(g).all() for g in grads)
    return float(loss.detach())


@step("3 spconv forward and backward on the GPU")
def check_spconv():
    return f"loss fp32 {spconv_once(False):.4f}, loss AMP {spconv_once(True):.4f}, gradients finite"


@step("4 Pointcept clone and patch")
def prepare_pointcept(folder: Path):
    if not (folder / ".git").exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", POINTCEPT_URL, str(folder)], check=True)
    git("checkout", "--quiet", POINTCEPT_COMMIT, cwd=folder)
    already = subprocess.run(["git", "apply", "--reverse", "--check", str(PATCH)], cwd=folder,
                             capture_output=True).returncode == 0
    if not already:
        git("apply", "--check", str(PATCH), cwd=folder)
        git("apply", str(PATCH), cwd=folder)
    changed = git("status", "--short", cwd=folder).splitlines()
    return f"commit {git('rev-parse', '--short', 'HEAD', cwd=folder)}, patch {'was already' if already else 'now'} applied, " \
           f"{len(changed)} files changed"


@step("5 patched Pointcept imports")
def check_pointcept_imports():
    import pointcept.datasets as datasets
    import pointcept.models as models
    from pointcept.datasets.builder import DATASETS
    from pointcept.engines.hooks.builder import HOOKS
    from pointcept.engines.train import TRAINERS
    from pointcept.models.builder import MODELS

    import pointcept.engines.defaults  # noqa: F401
    import pointcept.engines.hooks  # noqa: F401

    assert MODELS.get("SpUNet-v1m1") is not None and MODELS.get("DefaultSegmentor") is not None
    assert DATASETS.get("SemanticKITTIDataset") is not None
    assert TRAINERS.get("DefaultTrainer") is not None
    for needed in ("CheckpointLoader", "ModelHook", "IterationTimer", "InformationWriter", "CheckpointSaver"):
        assert HOOKS.get(needed) is not None, f"hook {needed} is missing"
    assert HOOKS.get("SemSegEvaluator") is None, "the evaluator hook is still registered"
    return f"models, datasets ({datasets.__name__}), trainer and hooks import; SemSegEvaluator is not registered " \
           f"({models.__name__})"


@step("6 scatter_min replacement")
def check_scatter_min():
    import torch
    from pointcept.datasets.utils import scatter_min

    generator = torch.Generator().manual_seed(0)
    src = torch.randint(-1000, 1000, (5000, 3), generator=generator)
    index = torch.randint(0, 7, (5000,), generator=generator)
    index[:7] = torch.arange(7)  # every group has at least one row
    got, _ = scatter_min(src, index, dim=0)
    want = torch.stack([src[index == g].min(dim=0).values for g in range(7)])
    assert torch.equal(got, want), "scatter_min differs from the reference"
    return "equal to a per-group minimum computed the slow way (5000 rows, 7 groups)"


def fake_scan(rng):
    """A LiDAR-like scan: 64 laser rows x 2048 directions hitting flat ground or a wall."""
    import numpy as np

    elevation = np.deg2rad(np.linspace(3, -25, 64))[:, None]
    azimuth = np.linspace(-np.pi, np.pi, 2048, endpoint=False)[None, :]
    wall = np.repeat(rng.uniform(5, 80, 64), 32)[None, :]             # horizontal distance to a wall
    ground = np.where(elevation < 0, 1.73 / np.maximum(np.sin(-elevation), 1e-6), np.inf)
    r = np.minimum(ground, wall / np.cos(elevation))
    keep = (r < 120) & (rng.random(r.shape) > 0.1)
    r = r + rng.normal(0, 0.02, r.shape)
    xyz = np.stack([r * np.cos(elevation) * np.cos(azimuth), r * np.cos(elevation) * np.sin(azimuth),
                    r * np.sin(elevation) * np.ones_like(azimuth)], axis=-1)[keep]
    segment = rng.integers(0, 19, len(xyz)).astype(np.int32)
    segment[rng.random(len(xyz)) < 0.03] = -1                          # unlabeled
    return dict(coord=xyz.astype(np.float32), strength=rng.random((len(xyz), 1), dtype=np.float32),
                segment=segment, name="synthetic")


@step("7 SpUNet training steps on synthetic scans")
def rehearsal(folder: Path, batch_size: int, iters: int):
    import numpy as np
    import torch
    from pointcept.datasets import point_collate_fn
    from pointcept.datasets.transform import Compose
    from pointcept.models import build_model
    from pointcept.utils.config import Config

    cfg = Config.fromfile(str(folder / CONFIG))
    model = build_model(cfg.model).cuda().train()
    params = sum(p.numel() for p in model.parameters())
    transform = Compose(cfg.data.train.transform)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.optimizer.lr, weight_decay=cfg.optimizer.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.enable_amp)
    rng = np.random.default_rng(0)
    torch.cuda.reset_peak_memory_stats()

    times, losses, points, voxels = [], [], 0, 0
    for _ in range(iters):
        scans = [fake_scan(rng) for _ in range(batch_size)]
        points = sum(len(s["coord"]) for s in scans) // batch_size
        batch = point_collate_fn([transform(s) for s in scans], mix_prob=cfg.mix_prob)
        batch = {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        voxels = len(batch["coord"]) // batch_size
        torch.cuda.synchronize()
        start = time.time()
        with torch.autocast("cuda", enabled=cfg.enable_amp):
            loss = model(batch)["loss"]
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        times.append(time.time() - start)
        losses.append(float(loss))
    assert all(np.isfinite(losses)), f"non-finite loss: {losses}"
    steady = sorted(times[1:])[len(times[1:]) // 2] if len(times) > 1 else times[0]
    return (f"{params / 1e6:.1f} M parameters; batch {batch_size} x ~{points} points -> ~{voxels} voxels per scan; "
            f"first step {times[0]:.2f} s, median later step {steady:.3f} s (GPU part only, synthetic data); "
            f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB; "
            f"loss {losses[0]:.3f} -> {losses[-1]:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pointcept-dir", type=Path, default=Path("/tmp/upstream/Pointcept"))
    parser.add_argument("--batch", type=int, default=12, help="scans per step in the rehearsal (upstream uses 12)")
    parser.add_argument("--iters", type=int, default=6)
    args = parser.parse_args()

    check_torch()
    check_imports()
    check_spconv()
    if prepare_pointcept(args.pointcept_dir):
        sys.path.insert(0, str(args.pointcept_dir))
        if check_pointcept_imports():
            check_scatter_min()
            rehearsal(args.pointcept_dir, args.batch, args.iters)

    write_json(results_dir("day1") / "install_check.json", RESULTS)
    failed = [r["step"] for r in RESULTS if not r["ok"]]
    print(f"\ncheck (e): {len(RESULTS) - len(failed)} of {len(RESULTS)} steps passed"
          + (f"; FAILED: {failed}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
