# Experts

Upstream code is never copied into this repo. Each expert is a pinned upstream commit plus one patch file kept here, so every change to upstream code is visible as a diff. Everything else an expert needs (config changes, launcher, output writer) is our own code in this repo.

| Expert | Upstream | Licence | Pinned commit | Patch | Status (15 Nov) |
| --- | --- | --- | --- | --- | --- |
| SpUNet (voxel) | [Pointcept](https://github.com/Pointcept/Pointcept), `configs/semantic_kitti/semseg-spunet-v1m1-0-base.py` | MIT | `77f87abe69bf098ebccf3e9b08400963954af6ac` (main, 2 Nov 2026) | `pointcept.patch` | **trained**: 50 of 50 epochs on molab, finished 15 Nov (run `spunet-v1`, last checkpoint in the private checkpoint repo). Alignment test passed. On all of `router_dev`: 61.2% mIoU, 88.4% point accuracy; on `router_train`: 60.1% mIoU (15 Nov, PLAN §16). Outputs for both roles are in the private outputs repo |
| CENet (range image) | [CENet](https://github.com/huixiancheng/CENet), `config/arch/senet-512.yml`, `senet-1024p.yml`, `senet-2048p.yml` | MIT | `9a84103d186a1f93637cae3d96426760deb04140` (main, 28 Mar 2023) | `cenet.patch` | **trained**: 160 of 160 epochs on molab, finished 16 Nov (run `cenet-v1`, 23.5 h over three sessions, last checkpoint in the private checkpoint repo). Alignment test passed on 20 frames. On all of `router_dev`: 54.6% mIoU, 86.9% point accuracy; on `router_train`: 55.6% mIoU (16 Nov, PLAN §16). Outputs for both roles are in the private outputs repo; 25.8% of the points share their pixel with a closer point |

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

## CENet: what differs from upstream (PLAN §5.2)

CENet unrolls a scan into an image of 64 rows, one pixel per laser direction, and segments that image with a 2D network. Upstream trains in three stages, each starting from the weights of the one before: 64 × 512 pixels for 100 epochs, 64 × 1024 for 30, 64 × 2048 for 30. `cenet.patch` changes four upstream files; every other difference is in `experts/cenet.py`, on top of the unchanged upstream config files. `tests/test_cenet.py` compares the results with upstream's configs.

| Item | Change | Where |
| --- | --- | --- |
| 1 Split | training reads `expert_train` only; the validation and test lists are empty | `build_data_config` |
| 1 No validation | upstream validates on sequence 08 after every epoch and keeps the best model (`SENet_valid_best`). With an empty validation list the patched trainer runs no validation pass and writes no such file | patch (`dataset/kitti/parser.py`, `modules/trainer.py`) |
| 1 Stages | stages 2 and 3 start from the **last** checkpoint of the stage before (upstream: from `SENet_valid_best`) | patch (`modules/trainer.py`) |
| 2 Class weights | `1 / (share + 0.001)` as upstream, with the class shares refitted on `expert_train` | `build_data_config`, `protocol/class_weights.py` |
| 3 Compatibility | `np.float` → `np.float32`; `torch.load(..., weights_only=False)`; `cv2`, `matplotlib` and `tensorboard` become optional (they only draw debug images, which are switched off; `tensorboardX` stands in); no progress bar | patch |
| Resume | a session can continue its own last checkpoint with optimizer, schedule and epoch; a call after every epoch lets the launcher upload it | patch (`modules/trainer.py`), `scripts/train_cenet.py` |
| 4 Per-point outputs | soft KNN, see below | `experts/cenet.py` |
| 5 `lost_pixel` | set for a point when a closer point occupies its pixel | `experts/cenet.py` |
| 6 Output format | float16 log-probabilities, one row per point in scan order, plus the `lost_pixel` flags | `scripts/dump_cenet.py`, `protocol/dumps.py` |

Kept as upstream: the model (6.78 M parameters), the losses, SGD, batch 6, 6 loader processes, mixed precision in training, the augmentation, the fixed seed 1024. Upstream's first stage runs two cosine cycles of 50 epochs (`first_cycle: 50`, `max_epochs: 100`); stages 2 and 3 run one cycle of 30.

### Training

    python scripts/restore_data.py --roles expert_train
    python scripts/train_cenet.py --time-stages 300    # timing only: 300 steps at each image width, nothing kept
    python scripts/train_cenet.py --until-epoch 1      # the first epoch of the schedule
    python scripts/train_cenet.py                      # carry on to epoch 160 (100 + 30 + 30)

The launcher behaves like the SpUNet one: it continues the run named by `--run` (default `cenet-v1`) from disk or from the checkpoint repo, uploads after every epoch, refuses a checkpoint of another recipe, and does nothing when `--until-epoch` is reached. Epochs are counted from 1 to 160 across the three stages.

### Outputs: the soft KNN

The network gives one class distribution per pixel, but several points can fall into one pixel, and the pixel only holds the closest of them. Upstream's post-processing (`postproc/KNN.py`) therefore lets each point look at the 7 × 7 pixels around its own pixel, keeps the 7 whose range is closest to the point's own range, drops those more than 2 m away (after a Gaussian weighting), and takes a vote among the kept pixels' most likely classes.

`soft_knn` in `experts/cenet.py` chooses the same pixels in the same way and averages their distributions instead of counting votes. So a point gets a full distribution, and two points in one pixel can get different ones. The "unlabeled" output of the network is left out, as in upstream's vote, and the rest is renormalised. Checked in `tests/test_cenet.py`: with one-hot pixel outputs the result equals upstream's vote for every point, and the function equals a point-by-point reference.

As in upstream, the point's own pixel always counts as one of the 7, even when a closer point occupies it. That is what the `lost_pixel` flag tells the router.

    python scripts/dump_cenet.py --run cenet-v1 --roles router_train router_dev
    python scripts/check_dumps.py --experts cenet --roles router_dev

Outputs are computed at the image width of the stage the checkpoint was trained in (2048 for the finished model), in full precision, with one forward pass.

## Working on this on a laptop

The tests that need torch and spconv are skipped when those are missing. To run them locally (any CUDA GPU with 4 GB is enough; all data is synthetic):

    uv venv --python 3.13 .venv313
    uv pip install --python .venv313 torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
    uv pip install --python .venv313 -c requirements.lock -r requirements.txt marimo==0.25.2 regex
    UPSTREAM_ROOT=<a folder> .venv313/Scripts/python -m experts.upstream
    UPSTREAM_ROOT=<a folder> .venv313/Scripts/python -m pytest -q

(`regex` is needed by Pointcept on Windows only. CENet hands a local function to its data loader processes, which Windows cannot start, so run it there with `--workers 0`.)
