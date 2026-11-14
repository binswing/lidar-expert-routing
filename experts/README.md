# Experts

Upstream code is never copied into this repo. Each expert is a pinned upstream commit plus one patch file kept here, so every change to upstream code is visible as a diff. Everything else an expert needs (config changes, launcher, output writer) is our own code in this repo.

| Expert | Upstream | Licence | Pinned commit | Patch | Status (14 Nov) |
| --- | --- | --- | --- | --- | --- |
| SpUNet (voxel) | [Pointcept](https://github.com/Pointcept/Pointcept), `configs/semantic_kitti/semseg-spunet-v1m1-0-base.py` | MIT | `77f87abe69bf098ebccf3e9b08400963954af6ac` (main, 2 Nov 2026) | `pointcept.patch` | code done; on molab, 14 Nov: epoch 1 of 50 trained (6.1 min), alignment test passed on 10 frames. Full run not started |
| CENet (range image) | [CENet](https://github.com/huixiancheng/CENet) | MIT | to be pinned | `cenet.patch` | not written yet |

Get the patched checkout (clone, pinned commit, patch; safe to repeat):

    python -m experts.upstream        # into $UPSTREAM_ROOT, default /tmp/upstream

The pins live in `experts/upstream.py`. `tests/test_experts.py` checks the patch against the data protocol without needing the upstream code.

## SpUNet: what differs from upstream (PLAN §5.1)

`pointcept.patch` changes upstream files. All other differences are made in one function, `build_config` in `experts/spunet.py`, on top of the unchanged upstream config file. `tests/test_spunet.py` compares the result with the upstream config and fails if anything else differs.

| Item | Change | Where |
| --- | --- | --- |
| 1 Split | upstream's `train` / `val` / `test` are replaced by the four roles of our protocol; training reads `expert_train` only. The old names no longer exist, so code that asks for them fails | patch (`pointcept/datasets/semantic_kitti.py`), `build_config` |
| 2 Clip box | upstream clamps every coordinate into x, y within 35.2 m and z in [−4, 2] m. Our box is ±1000 m on every axis and clamps nothing: the packed data cannot hold a coordinate beyond 327 m. `scripts/data_extent.py` checks this on the data and reports how many labelled points upstream's box would have moved | `build_config`, `CLIP_BOX` |
| 3 No evaluation | `evaluate=False`; the validation and test data sets and the two evaluator hooks (`SemSegEvaluator`, `PreciseEvaluator`, both of which read sequence 08 upstream) are removed; the last checkpoint is the model | `build_config`; the patch also stops the evaluator module from being imported |
| 3 Checkpoints | upstream already saves model, optimizer, schedule and epoch after every epoch. The launcher uploads that file after every epoch and continues from it in the next session | `scripts/train_spunet.py` |
| 4 Class weights | `−ln(f_c)`, the formula behind upstream's hard-coded list, refitted on `expert_train` | `protocol/class_weights.py`, `data/class_counts.json` |
| 5 Outputs | one forward pass per scan, no test-time augmentation; float16 log-probabilities, one row per point in scan order | `scripts/dump_spunet.py`, `protocol/dumps.py` |
| 6 Imports | only the sparse U-Net family, the SemanticKITTI dataset and the non-evaluator hooks are imported; `torch_scatter.scatter_min` is replaced by a local function; `open3d`, `torch_cluster`, `peft` become optional | patch |
| 7 Batch | 12 scans on one GPU, learning rate unchanged | `build_config` |

Also switched off: logging to Weights & Biases (`enable_wandb=False`).

### Training

    python scripts/restore_data.py --roles expert_train
    python scripts/train_spunet.py --until-epoch 1     # first epoch of the 50-epoch schedule: the timing run
    python scripts/train_spunet.py                     # carry on to epoch 50

- The launcher always continues the run named by `--run` (default `spunet-v1`): from the local disk if a checkpoint is there, else from the private checkpoint repo, else from scratch. Repeating a command whose `--until-epoch` is reached does nothing.
- A checkpoint is only continued by the same recipe (upstream commit, patch, epochs, batch size, seed, clip box, class weights). Otherwise the launcher stops.
- The learning-rate schedule is built for all 50 epochs before a session is shortened, so a short session is the first part of the full run. Checked: the learning rates logged across a stop and a restart equal those of an uninterrupted schedule.
- A continued session uses seed + (epochs done), so it does not replay the shuffling of the first session. A run with interruptions is therefore not bit-identical to one without.
- After every upload the history of the checkpoint repo is squashed, so old checkpoints do not fill the storage quota. Whether this frees the quota at once has not been verified.

### Outputs and the alignment test (PLAN §5.3)

    python scripts/dump_spunet.py --run spunet-v1 --roles router_train router_dev
    python scripts/check_dumps.py --experts spunet --roles router_dev

- The output path is upstream's validation path: the scan is voxelised once (one random point per 5 cm voxel is the voxel's input, drawn with a fixed seed per frame), the network runs once, and every point takes the output of its voxel. Points that share a voxel therefore have the same row. Upstream's test path additionally averages over 4 rotations and over several voxelisations; both are left out (no test-time augmentation).
- Inference runs in full precision, as upstream's evaluation code does. (spconv 2.3.8 also has no half-precision path for a model in evaluation mode.)
- `check_dumps.py` checks 10 sample frames per role: one row per point, float16, finite, rows are distributions, and the most likely class equals the label far more often than chance. `tests/test_spunet.py` also checks the point-to-voxel mapping exactly, with a stand-in network whose output depends only on the voxel position.
- An output folder belongs to one checkpoint; outputs for `expert_train` frames are refused.

## CENet (not written yet; PLAN §5.2)

1. Train on `expert_train`; no per-epoch validation and no `_valid_best` checkpoint; stages 2 and 3 start from the previous stage's last checkpoint.
2. Class weights `1 / (f_c + 0.001)` refitted on `expert_train`.
3. `np.float` → `np.float32`; `torch.load(..., weights_only=False)`.
4. Soft KNN (k = 7) that averages the softmax of neighbouring pixels, so each point gets its own distribution.
5. A per-point `lost_pixel` flag (a closer point occupies the point's pixel).
6. Dump per-point fp16 log-probabilities (N × 19) in the original point order.

## Working on this on a laptop

The tests that need torch and spconv are skipped when those are missing. To run them locally (any CUDA GPU with 4 GB is enough; all data is synthetic):

    uv venv --python 3.13 .venv313
    uv pip install --python .venv313 torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
    uv pip install --python .venv313 -c requirements.lock -r requirements.txt marimo==0.25.2 regex
    UPSTREAM_ROOT=<a folder> .venv313/Scripts/python -m experts.upstream
    UPSTREAM_ROOT=<a folder> .venv313/Scripts/python -m pytest -q

(`regex` is needed by Pointcept on Windows only.)
