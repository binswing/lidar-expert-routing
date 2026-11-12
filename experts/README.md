# Expert patches

Upstream code is never copied into this repo. Each expert is a pinned upstream commit plus one patch file kept here, so every change we made is visible as a diff.

| Expert | Upstream | Licence | Patch | Status |
| --- | --- | --- | --- | --- |
| SpUNet (voxel) | [Pointcept](https://github.com/Pointcept/Pointcept), `configs/semantic_kitti/semseg-spunet-v1m1-0-base.py` | MIT | `pointcept.patch` | not written yet |
| CENet (range image) | [CENet](https://github.com/huixiancheng/CENet) | MIT | `cenet.patch` | not written yet |

The upstream commit each patch applies to is recorded here when the patch is written.

## Planned changes (docs/PLAN.md §5)

### `pointcept.patch`

1. Train on `expert_train` only (upstream hard-codes `split2seq`).
2. Widen the `PointClip` box. Upstream clamps every point into x, y ∈ [−35.2, 35.2] m and z ∈ [−4, 2] m, which squashes far and high points onto the box faces. New box (−100, −100, −10, 100, 100, 10), with an assertion that no labelled `expert_train` point is clamped.
3. `evaluate=False`, no `PreciseEvaluator` hook (it tests on sequence 08), a checkpoint every epoch, resume support.
4. Class weights `−ln(f_c)` refitted on `expert_train`.
5. No test-time augmentation; dump per-point fp16 log-probabilities (N × 19) in the original point order.
6. Trim `pointcept/models/__init__.py` to SpUNet; replace `torch_scatter.scatter_min` with `torch.Tensor.scatter_reduce(..., reduce="amin")`.
7. Batch 12 on one GPU, learning rate unchanged.

### `cenet.patch`

1. Train on `expert_train`; no per-epoch validation and no `_valid_best` checkpoint; stages 2 and 3 start from the previous stage's last checkpoint.
2. Class weights `1 / (f_c + 0.001)` refitted on `expert_train`.
3. `np.float` → `np.float32`; `torch.load(..., weights_only=False)`.
4. Soft KNN (k = 7) that averages the softmax of neighbouring pixels, so each point gets its own distribution.
5. A per-point `lost_pixel` flag (a closer point occupies the point's pixel).
6. Dump per-point fp16 log-probabilities (N × 19) in the original point order.
