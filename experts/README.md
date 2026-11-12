# Expert patches

Upstream code is never copied into this repo. Each expert is a pinned upstream commit plus one patch file kept here, so every change we made is visible as a diff.

| Expert | Upstream | Licence | Pinned commit | Patch | Status |
| --- | --- | --- | --- | --- | --- |
| SpUNet (voxel) | [Pointcept](https://github.com/Pointcept/Pointcept), `configs/semantic_kitti/semseg-spunet-v1m1-0-base.py` | MIT | `77f87abe69bf098ebccf3e9b08400963954af6ac` (main, 2 Nov 2026) | `pointcept.patch` | import changes only (item 6 below); not yet run on molab |
| CENet (range image) | [CENet](https://github.com/huixiancheng/CENet) | MIT | to be pinned | `cenet.patch` | not written yet |

Apply a patch to a fresh checkout of the pinned commit:

    git clone https://github.com/Pointcept/Pointcept.git && cd Pointcept
    git checkout 77f87abe69bf098ebccf3e9b08400963954af6ac
    git apply /path/to/this/repo/experts/pointcept.patch

`scripts/molab/check_install.py` does this and then checks that the patched code imports and trains for a few steps on synthetic scans.

## `pointcept.patch`

### Done: imports (PLAN §5.1 item 6)

Pointcept imports every model, dataset and hook at start-up, and several of them need compiled packages that have no build for molab's torch 2.11 + CUDA 13. The patch removes or relaxes exactly those imports:

| File | Change | Why |
| --- | --- | --- |
| `pointcept/models/__init__.py` | import only the sparse U-Net family | the other families need `pointops`, `ocnn` and similar compiled ops |
| `pointcept/models/default.py` | `torch_scatter`, `torch_cluster`, `peft` become optional | used only by classes we never build |
| `pointcept/datasets/__init__.py` | import only `SemanticKITTIDataset` | the other datasets are unused |
| `pointcept/datasets/semantic_kitti.py` | `open3d` becomes optional | used only by the image-point dataset variant |
| `pointcept/datasets/utils.py` | `torch_scatter.scatter_min` replaced by a local function built on `Tensor.scatter_reduce(reduce="amin")` | `torch_scatter` has no wheel for this torch build |
| `pointcept/engines/hooks/__init__.py` | the evaluator hooks are not imported | they need `pointops`, and the experts run no validation or test pass during training |

The plan expected only the first and fifth of these. The other four come from a static import scan of the pinned commit, which is newer than the version the plan was written against. The same scan added `scipy`, `pillow`, `yapf`, `termcolor`, `tensorboardX`, `wandb` and `packaging` to `requirements.txt`; these are plain Python packages that Pointcept imports on the training path. `wandb` is only imported, never used: logging to it is switched off in our config.

### Still to do (PLAN §5.1 items 1-5, 7)

1. Train on `expert_train` only (upstream hard-codes `split2seq`).
2. Widen the `PointClip` box. Upstream clamps every point into x, y ∈ [−35.2, 35.2] m and z ∈ [−4, 2] m, which squashes far and high points onto the box faces. New box (−100, −100, −10, 100, 100, 10), with an assertion that no labelled `expert_train` point is clamped.
3. `evaluate=False`, no `PreciseEvaluator` hook (it tests on sequence 08), a checkpoint every epoch, resume support.
4. Class weights `−ln(f_c)` refitted on `expert_train`.
5. No test-time augmentation; dump per-point fp16 log-probabilities (N × 19) in the original point order.
7. Batch 12 on one GPU, learning rate unchanged.

## `cenet.patch` (not written yet; PLAN §5.2)

1. Train on `expert_train`; no per-epoch validation and no `_valid_best` checkpoint; stages 2 and 3 start from the previous stage's last checkpoint.
2. Class weights `1 / (f_c + 0.001)` refitted on `expert_train`.
3. `np.float` → `np.float32`; `torch.load(..., weights_only=False)`.
4. Soft KNN (k = 7) that averages the softmax of neighbouring pixels, so each point gets its own distribution.
5. A per-point `lost_pixel` flag (a closer point occupies the point's pixel).
6. Dump per-point fp16 log-probabilities (N × 19) in the original point order.
