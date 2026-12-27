# Per-point expert routing for LiDAR semantic segmentation

Course project for CO3133 Deep Learning and Applications (HK252), due 13 Dec 2026.

A LiDAR scan is a cloud of about 120,000 3D points measured by a rotating laser sensor on a car. Semantic segmentation gives every point a class (car, road, person, ...). We train two segmentation networks ("experts") that see the scan in different ways, freeze them, and train a small **router** that decides, for each point, how much to trust each expert. The question is whether this routing beats simpler ways of combining the same two experts.

The full plan, including every fixed decision, is [docs/PLAN.md](docs/PLAN.md). This README is a summary; where they differ, the plan wins.

## Status (9 Dec 2026)

| Part | State |
| --- | --- |
| Data protocol, split lists, leakage guard, split tests | done |
| Label and metric configs | done |
| Day-1 checks: source zip layout, class counts | done (laptop) |
| Day-1 checks: molab disk, background process, installs | done on molab, 13 Nov (70 GiB disk test, 2 h background process, install check 7 of 7; PLAN §16) |
| Data pipeline (`scripts/pack_data.py`, `restore_data.py`) | done, 13 Nov: sequences 00-10 are in the private data repo (54 shards, 23,201 scans, 2,848,639,094 points, 22.79 GB); restored on molab and checked against the split lists and the day-1 counts (PLAN §16) |
| Metrics (`eval/metrics.py`) | done, with tests |
| Voxel expert (SpUNet): patch, config changes, launcher with resume, per-point outputs, alignment test | done; clip-box check and alignment test (on the epoch-1 model) passed on molab, 14 Nov (PLAN §16) |
| Range expert (CENet): patch, stage configs, launcher with resume, soft KNN outputs, `lost_pixel` flag | done; on molab, 15 Nov: timing of the three stages, first epoch, alignment test (on the epoch-1 model) passed (PLAN §16) |
| Trained experts | SpUNet: 50 of 50 epochs (4.3 h on molab, finished 15 Nov); **61.2% mIoU on `router_dev`**, 60.1% on `router_train`. CENet: 160 of 160 epochs (23.5 h over three sessions, finished 16 Nov); **54.6% mIoU on `router_dev`**, 55.6% on `router_train` (all numbers in PLAN §16) |
| Expert outputs in the private outputs repo (`scripts/pack_dumps.py`, `restore_dumps.py`) | done for both experts, `router_train` and `router_dev`: 82 shards, 37.25 GB, each expert's copy compared bit for bit on molab (15 and 16 Nov) |
| Fusion without training: mean of probabilities, mean of log-probabilities, oracle (`scripts/eval_fusion.py`) | done on `router_dev`, 17 Nov: mean of probabilities **63.6% mIoU**, mean of log-probabilities 62.5%, oracle 71.6% (best single expert 61.2%; PLAN §16) |
| Per-expert temperatures (`router/temperature.py`, `scripts/fit_temperatures.py`) | fitted on `router_train` on molab, 17 Nov: T = 2.21 for SpUNet, 1.94 for CENet (both were too sure); on `router_dev` this takes SpUNet's ECE from 7.33% to 1.91% and CENet's from 7.94% to 1.00% (PLAN §16) |
| Router inputs (`router/features.py`, `scripts/fit_feature_stats.py`) | done: the 13 inputs and their statistics on `router_train` (349,113,723 points), computed on molab on 17 Nov and stored with the checkpoints (PLAN §16) |
| Stacking baselines 6 and 6b (`router/losses.py`, `models.py`, `training.py`, `scripts/train_stacking.py`) | three seeds each trained and scored on molab, 17 Nov. mIoU on `router_dev`: baseline 6 mean 55.1% (range over seeds 0.3), baseline 6b mean 54.9% (range 0.1), both below the best single expert (61.2%); no run ever predicts bicyclist, a class `router_train` does not contain (PLAN §16) |
| Router (`router/models.py`, `losses.py`, `diagnostics.py`, `scripts/train_router.py`) | all 18 runs of the grid (6 settings × 3 seeds) trained on molab, 17 Nov: **63.67% to 63.86% mIoU on `router_dev`** by setting; the best is λ_r = 1, τ = 1, 63.86% (range over seeds 0.07), against 63.6% for the plain average and 55.06% for stacking; λ_r = 1, τ = 1 is the configuration fixed at Gate 2 (PLAN §16) |
| Baselines 4 and 5, class-wise and global weights (`router/weights.py`, `scripts/fit_weights.py`) and the exact stored scores of every method with fixed weights (`scripts/eval_fusion.py --store`) | fitted and scored on molab, 18 Nov; fitted again the same day with the two classes that `router_train` lacks held at 1/2 (converged in 47 of 300 iterations): **baseline 4 59.62% and baseline 5 61.39% mIoU on `router_dev`**, both below the plain average; exact values of every method with fixed weights stored (plain average 63.65%) (PLAN §16) |
| Baseline 7, AMVNet-style refinement (`router/neighbours.py`, `scripts/train_amvnet.py`) | three seeds trained and scored on molab, 18 Nov: **mean 62.14% mIoU on `router_dev`** (range over seeds 0.71), below the plain average (63.65%) and level with the geometric mean it keeps where the experts agree (62.20%) (PLAN §16) |
| Gate 2 summary (`scripts/gate2.py`) | run on molab, 18 Nov: **the primary rule holds**, router − stacking +8.79 points (95% interval +3.50 to +10.74); the second comparison holds by its rule, router − plain average +0.21 points against a seed range of 0.07, but its 95% interval (−0.49 to +1.09) includes zero; stored as `router/gate2.json` (PLAN §6, §16) |
| RQ2 ablations (`scripts/ablations.py`) | run on molab, 18 Nov: 27 runs with seeds 0, 1, 2, each changing one thing in the router of Gate 2 (63.86%): without the geometry inputs 63.15%, no routing loss 63.54%, T = 1 63.55%, without the uncertainty inputs 63.63% (each lower by the rule, and each below the plain average, 63.65%); no balance loss gives the same mIoU in every seed; τ from 0.1 to 4 gives 63.78% to 63.94%. Per-point vs neighbourhood (`scripts/neighbourhood.py`, `scripts/fit_neighbourhood_stats.py`, `--neighbourhood` in the three training scripts), run on molab, 9 Dec: with the 76 neighbourhood inputs the router reaches 64.76% (+0.91, higher by the rule), baseline 7 63.41% (+1.27, higher), stacking 55.16% (+0.10, within its seed range); router_dev only, and the router of the main result stays per-point. Its size control, the per-point router at width 92 (10,030 parameters, `--hidden 92`), run 9 Dec: 63.91% (+0.05, within the seed ranges), so at about the same size the neighbourhood inputs add 0.86 points (PLAN §10, §16) |
| Calibration: baseline 8 (global temperature, DeptS) and the calibration head (`router/calibration.py`, `router/methods.py`, `scripts/fit_calibration.py`) | code written and tested on the laptop, 18 Nov: each fitted by NLL on `router_dev` for the 20 methods (each seed apart), after checking that each method's output gives its stored mIoU; compared on `final_eval` only. Fitted on molab, 19 Nov, for all 20 methods: every method's stored mIoU reproduced exactly, no predicted class changed; 6 of the 20 head fits reached their cap of 500 iterations (PLAN §7, §8, §16) |
| final_eval (`scripts/final_eval.py`, `eval/accumulate.py`) | code written and tested on the laptop, 9 Dec: both experts' outputs for sequence 08 computed in the session, every method and its calibrated versions scored once and stored before anything is printed, then both rules of §6, the bootstrap, gap closed and the tables of RQ1, RQ3, RQ4 and RQ6 from the stored scores. **Scored once on molab, 8 Dec:** router 64.59% mIoU, stacking 54.44% (the primary rule holds, +10.15 points), plain average 65.64% (the second comparison does not hold, −1.05 points; almost all of it on the class truck); the router is the best of all methods at 30 m and more (49.17%). RQ5 and the neighbourhood ablation were deferred (PLAN §11, §16) |
| RQ5, a sparser sensor (`protocol/sparse.py`, `scripts/rq5.py`) | design fixed on 9 Dec before it ran (odd rows of CENet's range image removed, about half the points; experts re-run, nothing retrained; full and sparse input compared on the same points). **Run on molab, 9 Dec** (23.6 min; 50.58% of the labelled points kept): every method loses 2.59 to 6.06 mIoU points; the router 3.48, less than the plain average (4.23) and baseline 7 (5.24), but more than averaging at 30 m and more (10.42 against 9.31); the plain average stays ahead (61.54% against 61.14%) (PLAN §10, §16) |

**Results** (every number in PLAN §16; the report in [report/](report/README.md)). On `router_dev`: the voxel expert alone 61.2% mIoU, the range expert 54.6%, their plain average 63.6% (63.3% with the fitted temperatures), baselines 4 and 5 59.6% and 61.4%, the AMVNet-style refinement 62.1%, the two stacking baselines 55.1% and 54.9%, the oracle 71.6%; the router 63.86% (range over seeds 0.07). **On `final_eval` (sequence 08, scored once on 8 Dec):** the router 64.59%, stacking 54.44%, the plain average 65.64%, the voxel expert 63.05%, the oracle 73.25%. The pre-registered claim holds on both splits (router − stacking +8.79 and +10.15 points). The router does not beat plain averaging: +0.21 points on `router_dev`, −1.05 on `final_eval`, and on both the bootstrap interval includes zero; on `final_eval` almost all of the difference is the class truck. The router is the best method at 30 m and more (49.17% on `final_eval`), and it adds 3.1 ms per scan to the experts. With half of the laser rows removed at test time (RQ5, `final_eval`, nothing retrained) it loses 3.48 points, less than the plain average (4.23), which still stays ahead (61.54% against 61.14% on the kept points). Given the experts' predictions at each point's 15 nearest neighbours as 76 more inputs (RQ2, `router_dev` only), the router reaches 64.76% (+0.91), baseline 7 63.41% (+1.27) and stacking 55.16% (+0.10); a per-point router of the same size (10,030 parameters) reaches 63.91%.

## Data protocol

Dataset: SemanticKITTI, sequences 00-10 (the labelled ones). Each sequence is one drive. Roles are whole sequences, so near-identical consecutive frames never end up in two roles.

| Role | Sequences | Frames | Used for |
| --- | --- | ---: | --- |
| `expert_train` | 00, 01, 02, 03, 04, 05, 07 | 15,237 | training the two experts |
| `router_train` | 09, 10 | 2,792 | training the router and every learned baseline; fitting per-expert temperatures |
| `router_dev` | 06 | 1,101 | hyperparameters, both gates, fitting post-hoc calibrators |
| `final_eval` | 08 | 4,071 | one evaluation of every method after everything is frozen |

Rules:

- The router side never sees a frame the experts trained on. `protocol.splits.check_not_expert` raises if one appears.
- No public checkpoints. They are all trained on sequences that include our router and dev sequences.
- Experts train on a fixed schedule, keep the last epoch, and run no validation or test pass during training.
- Preprocessing that depends on data (class weights, feature normalisation, temperatures) is fitted on the training role of the model being trained.
- Sequence 08 is evaluated once. Sequences 11-21 (the hidden test set) are never downloaded.
- Known limitation: different KITTI drives may pass the same streets, so some spatial overlap between sequences cannot be ruled out.
- Known limitation: `router_train` has no bicyclist and no motorcyclist points, and `router_dev` has no motorcyclist points. The splits were kept; baseline 6b and the seen-class mIoU below exist because of this.

Labels: the raw label is the lower 16 bits of each `.label` entry, mapped with the standard `learning_map` to 19 classes plus "unlabeled" (ignored). See [configs/semantickitti_classes.yaml](configs/semantickitti_classes.yaml).

## Pre-registered claim (fixed 9 Nov 2026)

**Primary claim:** the router's overall 19-class mIoU beats the stacking baseline, which uses the same experts and the same inputs, on `router_dev` and on `final_eval`.

"Stacking" here is the better of plain stacking (baseline 6) and residual stacking (baseline 6b), chosen by mean `router_dev` mIoU over the three seeds. This was changed on 13 Nov 2026, before any result existed, because `router_train` lacks two classes that plain stacking can therefore never predict.

Decision rule, over seeds 0, 1, 2:

    mean(router) − mean(stacking) > max(range(router), range(stacking)),   range = max − min over seeds

**Second comparison (added 17 Nov 2026, before any router was written or trained):** the router against the best baseline of any kind on `router_dev`, chosen among baselines 1 to 7 at Gate 2, with the same rule (a baseline without seeds has range 0). It is reported beside the primary result and replaces nothing. It was added because, with one seed, both stacking baselines scored below the best single expert, so the primary rule alone would be passed by a router that merely matched plain averaging.

Secondary results are always reported and never promoted to the headline: mIoU on points at 30 m or more; calibration (ECE, NLL, Brier) before and after post-hoc calibration; the mIoU drop when half of the 64 laser rows are removed at test time.

Gates:

- **Gate 1, 22 Nov** (`router_dev`): continue if the oracle is at least about 3 mIoU above the best single expert and averaging or stacking beats the best single expert. Measured by 17 Nov: the oracle is 10.4 points above and plain averaging 2.5 points above, so the project continues; stacking is below the single expert.
- **Gate 2, 29 Nov** (`router_dev`): apply the decision rule. If it fails, the report is a negative result with full ablations, and `final_eval` still runs once for every method. Applied on 18 Nov with every input stored: the rule holds (+8.79 points against a seed range of 0.36), and the router configuration, the stacking variant and the best baseline are fixed.

## Method

Experts, both trained from scratch on `expert_train` and then frozen:

- **SpUNet** (voxel): a sparse 3D convolutional U-Net on a 5 cm grid, from Pointcept.
- **CENet** (range image): the scan is unrolled into a 64 × 2048 image, one pixel per laser direction, and segmented with a 2D CNN.

Each expert writes, for every point, the log of its class distribution (19 values).

Router: a small MLP (about 5k parameters) that outputs one weight per expert for each point. The fused prediction is the weighted sum of the experts' temperature-scaled probabilities:

    p_i(c) = Σ_k w_ik · softmax(logp_ik / T_k)_c,   w_i = softmax(g(s_i))

Router inputs `s_i`: each expert's confidence, entropy and top-2 margin; whether the experts disagree and by how much; range, elevation angle, intensity and local point density; a flag for points hidden behind a closer point in the range image.

Loss: `L = L_seg + λ_r · L_route + λ_b · L_bal`

- `L_seg`: class-weighted cross-entropy plus Lovász-Softmax on the fused prediction.
- `L_route`: KL divergence between the routing weights and a target that favours the expert giving the true class more probability.
- `L_bal`: a penalty, per range bin, that stops the router from collapsing onto one expert.

The router starts with equal weights, which is the plain average of the two experts, and learns from there.

Details and default values: PLAN §7.

## Baselines

All use the same two experts and the same splits. Learned baselines train on `router_train`, are tuned on `router_dev`, and run 3 seeds.

1. Each single expert.
2. Mean of probabilities.
3. Mean of log-probabilities.
4. Class-wise static weights.
5. Global learned weights.
   - 4 and 5 are fitted once by NLL on `router_train`, at the experts' temperatures. The fit is deterministic, so they have no seeds (PLAN §16, 17 Nov).
6. **Stacking MLP (the key control):** sees both experts' log-probabilities plus every router input, has more capacity than the router, and uses the same loss, optimizer, epochs and seeds.
   - **6b, residual stacking:** the same MLP added as a correction on top of the mean of log-probabilities, meant to keep the two classes that `router_train` lacks. It did not, with any of the three seeds: like plain stacking it never predicts bicyclist (PLAN §16, 17 Nov).
7. AMVNet-style refinement (simplified): where the two experts disagree, a small head looks at the point's 15 nearest neighbours; elsewhere the experts' geometric mean is kept.
8. Calibration baselines: global temperature scaling and depth-aware scaling (DeptS).

## Metrics

Defined in PLAN §9 and fixed in [configs/metrics.yaml](configs/metrics.yaml).

- **mIoU:** one confusion matrix over all labelled points of a split; mean over the classes that have at least one ground-truth point there. Absent classes are "n/a", never 0.
- **Range-bin mIoU:** the same on points whose 3D distance to the sensor is in 0-10, 10-20, 20-30, 30-40 or 40+ m.
- **Seen-class mIoU:** mIoU over the 17 classes that have points in `router_train`, shown beside the 19-class number.
- **Calibration:** ECE (15 bins), NLL, Brier.
- **Oracle ceiling:** per point, the expert that gave the true class more probability.
- **Cost:** parameters, added latency per frame, peak GPU memory.

## Compute

molab cloud notebooks: one NVIDIA RTX PRO 6000 Blackwell (96 GB), 20 CPUs, 160 GiB RAM, torch 2.11.0+cu130. A session lasts at most 12 hours and only 1 GB persists, so data, expert outputs and checkpoints live in private Hugging Face repos and long runs checkpoint every epoch and resume.

## Data access

We cannot redistribute the data. To rebuild it:

1. Register at [cvlibs.net](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) and get the KITTI odometry Velodyne scans (`data_odometry_velodyne.zip`).
2. Get the labels (`data_odometry_labels.zip`) from [semantic-kitti.org](http://www.semantic-kitti.org/dataset.html).
3. Pack with `scripts/pack_data.py` (it reads only sequences 00-10 from the Velodyne zip, over HTTP range requests) and restore the KITTI layout with `scripts/restore_data.py`. The packed data goes to your own private Hugging Face dataset repo, named in [configs/storage.yaml](configs/storage.yaml).

Licence: CC BY-NC-SA, non-commercial. Cite SemanticKITTI (Behley et al., ICCV 2019) and KITTI (Geiger et al., CVPR 2012).

## Reused code

Upstream code is not copied into this repo. Each expert is an upstream checkout plus a patch file in [experts/](experts/README.md).

| Source | Licence | What we use | Our changes |
| --- | --- | --- | --- |
| [semantic-kitti-api](https://github.com/PRBonn/semantic-kitti-api) | MIT | `learning_map` (raw label → class); `color_map` (the class colours) | copied unchanged into `configs/semantickitti_classes.yaml`; the colours of the 19 classes into `scripts/example_scans.py` |
| [Pointcept](https://github.com/Pointcept/Pointcept) | MIT | SpUNet model, config, transforms and training loop | `experts/pointcept.patch` (imports, split names); every other difference is in `experts/spunet.py` |
| [CENet](https://github.com/huixiancheng/CENet) | MIT | model, losses, data loading and training loop; the neighbour search of its KNN post-processing is re-implemented for the soft KNN | `experts/cenet.patch` (validation off, resume, old names); every other difference is in `experts/cenet.py` |
| [Calib3D](https://github.com/worldbench/Calib3D) | Apache-2.0 | DeptS calibration (`Depth_Aware_Scaling` in `calib_model.py`, commit `88b73ec`), re-implemented, no code copied | `router/calibration.py`: the same form, start values and entropy threshold; fitted by full-batch NLL like the other calibrators; its temperature kept at 0.05 or more (PLAN §16, 18 Nov) |
| Lovász-Softmax loss (Berman, Triki and Blaschko, CVPR 2018, [arXiv:1705.08790](https://arxiv.org/abs/1705.08790)) | paper; no code copied | the loss definition | written from the paper in `router/losses.py` and tested against its set definition |

Everything else (protocol, data pipeline, metrics, router, baselines) is our own code.

## How to reproduce

Everything except the laptop checks ran in molab notebooks: one NVIDIA RTX PRO 6000 (96 GB), sessions of at most 12 h, nothing kept on disk between sessions. The exact notebook cells are in [scripts/molab/README.md](scripts/molab/README.md), together with the list of every cell that was run. PLAN §16 records each run with its output; the saved notebooks are git-ignored. Long steps run as background jobs (`scripts/molab/job.py start|status|stop`) and carry on after a session ends.

**Once.** Create a Hugging Face account and the three private repos named in [configs/storage.yaml](configs/storage.yaml). Store `HF_TOKEN`, `GITHUB_TOKEN` and `KITTI_VELODYNE_URL` as molab secrets; they are never in code. Get the data as in [Data access](#data-access).

**Every session.** Install with `python scripts/molab/install.py` (exact versions in `requirements.lock`; never change torch's version or CUDA build), then restore what the step needs: `scripts/restore_data.py --roles <roles>` and `scripts/restore_dumps.py --experts spunet cenet [--roles <roles>]`.

**Tests.** `python -m pytest`. The plain suite needs only numpy, pyyaml and pytest. The tests of the router side need torch and scipy and are skipped without them.

**The steps, in order.** Every script refuses when something it needs is missing or does not fit (other checkpoints, other temperatures, another recipe). It stores its result in the checkpoint repo, and when called again it reports the stored result instead of computing it again. Times are those measured on molab.

| # | Step | Commands | Time |
| --- | --- | --- | --- |
| 1 | Data: sequences 00-10 into the private data repo | `scripts/pack_data.py` | 35 min |
| 2 | Voxel expert (SpUNet) on expert_train | `scripts/train_spunet.py`, as a background job | 4.3 h |
| 3 | Range expert (CENet) on expert_train | `scripts/train_cenet.py`, as a background job over three sessions | 23.5 h |
| 4 | The experts' outputs for router_train and router_dev, stored | `scripts/dump_spunet.py --run spunet-v1 --roles router_train router_dev`, `scripts/dump_cenet.py --run cenet-v1 --roles router_train router_dev`, `scripts/check_dumps.py --experts spunet cenet --roles router_train router_dev`, `scripts/pack_dumps.py --expert spunet` and `--expert cenet` | about 15 min of outputs, plus uploads |
| 5 | Each expert, both averages and the oracle on router_dev (Gate 1) | `scripts/eval_expert.py --expert spunet --role router_dev` (and cenet), `scripts/eval_fusion.py --role router_dev` | minutes |
| 6 | Temperatures, the router's input statistics, baselines 4 and 5, the stored results of every method with fixed weights | `scripts/fit_temperatures.py`, `scripts/fit_feature_stats.py`, `scripts/fit_weights.py`, `scripts/eval_fusion.py --role router_dev --store`, and the same with `--temperatures results/router/temperatures.json --weights results/router/weights.json --store` | about 1 h |
| 7 | Stacking, baselines 6 and 6b | `scripts/train_stacking.py --method stacking --seed S` and `--method stacking_residual --seed S`, S = 0, 1, 2 | about 10 min each |
| 8 | The router grid, 18 runs | `scripts/router_grid.py`, as a background job; `--table` prints it | 4.8 h |
| 9 | Baseline 7, AMVNet-style | `scripts/train_amvnet.py --seed S`, S = 0, 1, 2 | about 1 h |
| 10 | Gate 2: the three choices, both rules, the bootstrap | `scripts/gate2.py` | minutes |
| 11 | RQ2 ablations, 27 runs | `scripts/ablations.py`, as a background job; `--table` | 5.2 h |
| 12 | Calibrators for the 20 methods | `scripts/fit_calibration.py`, as a background job; `--table` | about 2 h |
| 13 | final_eval, once | `scripts/restore_data.py --roles final_eval`, `scripts/dump_spunet.py --run spunet-v1 --roles final_eval`, `scripts/dump_cenet.py --run cenet-v1 --roles final_eval`, `scripts/final_eval.py`; `--table` prints the stored result again, `--reliability` the data of the reliability diagrams | 30 min |
| 14 | RQ5, a sparser sensor, on final_eval (after step 13) | `scripts/rq5.py run`, as a background job (the experts' outputs for the full scans, the full-input pass, the sparse copy, the experts' outputs for it, the sparse-input pass); `scripts/rq5.py table` prints it again | 24 min (the full scans' outputs were still on disk from step 13) |
| 15 | RQ2, per-point vs neighbourhood, 9 runs and the 3 of its size control (after step 10) | `scripts/neighbourhood.py`, as a background job (the statistics of the 76 inputs with `scripts/fit_neighbourhood_stats.py`, the 9 runs with `--neighbourhood`, then the 3 router runs with `--hidden 92`); `--table` | about 2.6 h of training for the 9 (the neighbour searches not measured), 34 min for the size control |
| 16 | The report's example scans, from router_dev and the labels of router_train (after step 10) | `scripts/example_scans.py` (both figures as PNG with their LaTeX, stored under `examples/` in the checkpoint repo) | about 1 min after the restores (33 s for the pass over router_dev) |

Steps 2 and 3 write `spunet-v1` and `cenet-v1` to the checkpoint repo; later steps fetch everything they need from there. `scripts/final_eval.py` refuses to score sequence 08 a second time, so a reproduction needs fresh repos.

**Where the report's numbers come from.** The splits and the class distribution come from `scripts/make_splits.py` and `scripts/class_counts.py` (`data/class_counts.json`). The router_dev results come from `scripts/eval_fusion.py`, `scripts/router_grid.py --table` and `scripts/gate2.py`, the ablations from `scripts/ablations.py --table` and `scripts/neighbourhood.py --table`, and the calibrators from `scripts/fit_calibration.py --table`. Every final_eval number and Figs. 2 and 3 come from `scripts/final_eval.py --table`, Figs. 1 and 4 (the scans) from `scripts/example_scans.py`, Fig. 5 from `scripts/final_eval.py --reliability`, and RQ5 from `scripts/rq5.py table`.

**Day-1 checks on the laptop** (they need `fsspec`, `aiohttp` and the KITTI link from your own registration, in `KITTI_VELODYNE_URL` or a git-ignored `.env`):

    python scripts/make_splits.py --check                              # the frame lists match the protocol
    python scripts/check_zips.py --labels data_odometry_labels.zip     # layout and frame counts of both zips, read remotely
    python scripts/class_counts.py --labels data_odometry_labels.zip   # points per class, sequence and role

## Repository layout

    docs/PLAN.md                        the plan; single source of truth
    requirements.txt, requirements.lock packages; the lock holds the exact versions tested on molab
    configs/                            class map, metric definitions, storage repos
    data/splits/                        split definition (YAML) and frame lists
    protocol/splits.py                  split access and the leakage guard
    protocol/compact.py                 the compact data format (8 bytes per point)
    protocol/class_weights.py           class frequencies and loss weights per role (from data/class_counts.json)
    protocol/dumps.py                   the format of the experts' per-point outputs, and its checks
    protocol/dump_store.py              the shards those outputs are stored in on Hugging Face
    scripts/                            make_splits.py, day-1 checks, pack_data.py, restore_data.py, hf_store.py, molab/,
                                        data_extent.py, train_spunet.py, dump_spunet.py, train_cenet.py, dump_cenet.py,
                                        check_dumps.py, eval_expert.py, run_history.py, pack_dumps.py, restore_dumps.py,
                                        eval_fusion.py, fit_temperatures.py, fit_feature_stats.py, train_stacking.py,
                                        train_router.py (both on _fusion_run.py),
                                        router_grid.py (the 18 runs of the router grid as one job, and their tables),
                                        fit_weights.py (baselines 4 and 5), train_amvnet.py (baseline 7),
                                        gate2.py (Gate 2 from the stored files),
                                        ablations.py (the RQ2 ablations of the router as one job, and their tables),
                                        fit_calibration.py (baseline 8 and the calibration head for every method),
                                        final_eval.py (the single evaluation on final_eval, and its result),
                                        probe_rows.py and rq5.py (RQ5, the sparser sensor),
                                        fit_neighbourhood_stats.py and neighbourhood.py (the RQ2 ablation per-point vs
                                        neighbourhood: the statistics of its 76 inputs, its 9 runs and the 3 of its
                                        size control as one job, its tables),
                                        example_scans.py (the report's pictures of scans, chosen by rule)
    experts/                            pinned upstream commits, patch files, and our expert code (upstream.py, spunet.py, cenet.py)
    router/                             fusion.py (the two averages), temperature.py (T per expert), features.py (the 13 inputs),
                                        data.py (one scan with both experts' outputs), files.py (the fitted files and their checks);
                                        losses.py (L_seg, L_route, L_bal), models.py (the stacking baselines and the router),
                                        training.py (the loop), diagnostics.py (what the router does with its weights),
                                        runs.py (the runs of the grid; mean and range over seeds),
                                        weights.py (the fit of baselines 4 and 5), neighbours.py (baseline 7),
                                        methods.py (every method's output for one scan), calibration.py (baseline 8, the head)
    eval/                               metrics; accumulate.py (their sums on the GPU, for many methods at once)
    tests/                              split, config, metric and dump tests
    report/                             the LNCS report (LaTeX; compiled on Overleaf, see report/README.md)
    results/                            git-ignored; every reported number is produced here by a script
