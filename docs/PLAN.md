# Final plan: per-point expert routing for multi-view LiDAR segmentation

Version 2 · 9 Nov 2026 · **the single source of truth for this project.** It supersedes the kickoff doc, `plan-v2.md` and the feasibility check.
CO3133 Deep Learning and Applications (HK252), worth 40% of the grade, **due Sun 13 Dec 2026**.

Labels used below:
- **DECISION**: fixed.
- **DEFAULT**: a starting value, tunable on the dev split only.
- **OPEN**: decide by the date given.

To change anything in §4 or §6, first write the change and the reason into §16.

---

## 0. How to use this plan

1. Commit this file to the repo as `docs/PLAN.md`. Every coding session reads it first.
2. Replace the claude.ai Project instructions with the kickoff prompt in §15. The current instructions still say 10 weeks, a 24 GB GPU and nuScenes.
3. Start from an empty repo; the first coding task builds the scaffold in §13.

## 1. Verdict

**Feasible in 5 weeks on molab** with this scope:
- two experts trained from scratch: a voxel model (SpUNet, Pointcept) and a range-image model (CENet);
- SemanticKITTI only;
- primary claim: overall mIoU against a stacking baseline that gets the same inputs.

Every hardware and software blocker checked so far has a working answer (§3).

The open risk is scientific: will the router beat stacking? Gate 2 answers it on Sun 29 Nov, leaving two weeks for either outcome.

Prior evidence:
- **Fusion has room to help.** In AMVNet, on SemanticKITTI val, a range-view network scored 59.6 mIoU and a BEV network 58.9. Their geometric-mean ensemble reached 62.6 and AMVNet's learned refinement 65.2.
- **A learned gate is not automatically better than averaging.** In LiMoE on SemanticKITTI with 1% labels, the best single representation scored 47.06, averaging 47.96 and the learned gate 47.96.

## 2. What the course brief requires (and where this plan covers it)

| Brief requirement | Covered by |
| --- | --- |
| A model-related contribution (ensemble or aggregation mechanism, changed objective) | the router and its routing objective (§7) |
| A precisely stated strength, compared with a suitable baseline, with trade-offs | pre-registered claim (§6); baselines (§8); cost metrics (§9) |
| Data card: source, licence, collection, counts, labels, class distribution, examples, duplicates, bias | day-1 tasks (§11) |
| Split by related samples; fit preprocessing on training data only; checkpoints chosen on validation; test set reserved | protocol (§4) |
| Specify weights, frozen parts, loss, optimizer, schedule, batch, epochs, stopping rule, seeds | §5, §7 |
| Metrics, their meaning and their blind spots | §9 |
| Experiment matrix linking comparisons to research questions; ablations; difficult cases; seeds | §10 |
| Reproducible code: README, environment, commands, marked reuse of upstream code | §13; patches kept as files |
| English report in LNCS: Abstract, Intro and contributions, Related work, Method, Setup, Results, Limitations, Conclusion | week 5 (§11) |
| Submission: report PDF + code + checkpoints + configs + data-access instructions | week 5 |
| No-gos: closed models as the solution, copying, fabricated results, test-set tuning, selective reporting | §4, §6, §16 |

Rubric weights: Method 16 (problem 4, contribution 6, soundness 6), Experiment 16 (protocol 5, evidence 7, analysis 4), Presentation 8.

Negative findings earn credit for sound analysis but do not establish a strength.

The instructor may fund compute for 1-2 promising teams. Pitch with the Gate 1 results if they are strong.

**OPEN (ask now):** the brief says "your codebase must contain your own implementation work" and only explicitly allows AI for the report's language. Ask the instructor whether AI coding assistants are allowed, and disclose their use in the report either way.

## 3. Compute and storage (measured 8-9 Nov 2026 unless noted)

| Item | Value |
| --- | --- |
| Platform | molab (marimo cloud notebooks), free, "as long as usage is reasonable" |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 97,887 MiB, compute capability 12.0 (sm_120), driver 595.71.05; rough fp16 matmul 93 TFLOPS |
| CPU / RAM | 20 CPUs, 160 GiB (more than molab's documented 4 CPU / 32 GB) |
| Software | torch 2.11.0+cu130 preinstalled (sm_120 supported; **never change torch's version or CUDA build**, and install only with `scripts/molab/install.py`); nvcc 13.3 (can compile CUDA extensions); packages installed with `uv pip`. **13 Nov:** a notebook runs in the environment `/tmp/uv-venv` (Python 3.13.11, gVisor sandbox), which is recreated every session. The installer adds its own copy of torch 2.11.0 there (same version and CUDA 13.0 build; §16), about 1 minute per session. Exact versions: `requirements.lock` |
| Sparse convolution | `spconv-cu126==2.3.8` installs and runs forward and backward correctly on sm_120 (fp32 and AMP). A toy sparse encoder on a 116,132-voxel synthetic scan: 27 ms/iter fp32, 14 ms/iter AMP after a few seconds of one-time warm-up; peak 1.2 GB |
| Disk | real disk, not RAM: 20 GB written at about 2 GB/s and read at about 1.9 GB/s in `/tmp` and `/marimo`. Total capacity unknown (the sandbox reports a 2^63-byte placeholder), so **day-1 check: write 70 GB**. **13 Nov, check (c) passed:** 70 GiB written to `/tmp` at 2,168 MiB/s, read back and verified at 1,257 MiB/s, 0 corrupt chunks, available memory unchanged (159.8 GiB before and after) |
| Network | Hugging Face download 548 MB in 1.9 s (≈287 MB/s, unauthenticated). The KITTI Velodyne zip is 84.79 GB and the server accepts HTTP range requests (206). **13 Nov, pilot on sequence 04:** scans read from the Velodyne zip at 25 MB/s (uncompressed bytes) with 8 parallel readers; upload to Hugging Face at 77 MB/s; the 179 MB label zip from semantic-kitti.org took 714 s (0.25 MB/s). **13 Nov, full run:** 45.03 GB of scans read at 30 MB/s, 22.52 GB uploaded at 48 MB/s (2,094 s for 53 shards); restoring from Hugging Face: 22.52 GB downloaded and 56.29 GB written in 109 s |
| SpUNet on the real data (measured 14 Nov) | epoch 1 of 50: 1,269 steps of 12 scans in 6.1 min, of which 0.1 min waiting for data (16 loader processes); peak GPU memory 12.2 GiB; checkpoint upload 5 s. Projected from this epoch: 5.2 h for all 50 epochs. Restoring expert_train and router_dev (40.01 GB) took 84 s. **Full run, 14-15 Nov:** epochs 2 to 50 took 254.5 min as one background job (5.1 min per epoch, upload about 5 s each, peak 12.7 GiB), so all 50 epochs took 4.3 h |
| SpUNet outputs and scoring (measured 15 Nov) | outputs for the 1,101 scans of router_dev (134,652,688 points): 168 s, 0.153 s per scan, one forward pass each, while the CENet job trained on the same GPU. Scoring them with `scripts/eval_expert.py`: 0.066 s per scan, no GPU. Restoring router_dev in a new session: 2.69 GB in 11 s; expert_train: 37.32 GB in 73 s. One expert's outputs as float16 (N, 19): 5.12 GB for router_dev and 13.27 GB for router_train before compression (from the point counts). **Stored, 15 Nov:** outputs for the 2,792 scans of router_train in 399 s (0.143 s per scan); 41 shards, 18.38 GB (38.0 bytes per point), packed and uploaded in 329 s, of which 163 s upload (113 MB/s); all of it downloaded again and compared in 211 s. **CENet, 16 Nov:** outputs at 64 × 2048 for all 3,893 scans in 329 s (0.084 s per scan, forward pass and soft KNN); 41 shards, 18.87 GB (39.0 bytes per point with the `lost_pixel` flags); upload 568 s (33 MB/s; a third of the shards took about 33 s instead of 4 s); downloaded again and compared in 61 s; scoring 0.055 s per scan. **Restoring to per-frame files, 17 Nov:** 13.27 GB of SpUNet outputs in 118 s and 13.62 GB of CENet outputs in 177 s. **Temperature fit, 17 Nov:** all 337,315,584 labelled points of router_train on the GPU, per expert 5 s to load and 13 to 15 s to fit (6 or 7 evaluations of the NLL). `scripts/eval_fusion.py`: 0.38 to 0.43 s per scan. **Router inputs, 17 Nov:** the 13 inputs of all 349,113,723 points of router_train on the GPU at 0.012 s per scan (about 35 s in all), files already on the disk. **Stacking, 17 Nov:** 0.080 s per training step of 4 scans (reading, inputs, model, loss), 9.6 min for the 13,960 steps of one model; scoring router_dev 0.041 to 0.044 s per scan. Seeds 1 and 2 (17 Nov): 8.9 to 9.5 min per model at 0.073 to 0.079 s per step, 0.040 to 0.043 s per scan for scoring |
| CENet on the real data (measured 15 Nov) | 300 steps of 6 scans at each image width, from untrained weights: 0.115 s per step at 64 × 512 (6.7 GiB peak), 0.216 s at 64 × 1024 (13.3 GiB), 0.484 s at 64 × 2048 (16.6 GiB); waiting for data 9%, 6%, 3% of the time (6 loader processes). An epoch has 2,539 steps, so the projection is 4.9, 9.1 and 20.5 min per epoch and 8.1 + 4.6 + 10.2 = 22.9 h for the 100 + 30 + 30 epochs. The real first epoch took 4.9 min; checkpoint upload 3 s. **Full run, 15-16 Nov:** median 4.9, 9.2 and 21.4 min per epoch with its upload in stages 1, 2 and 3 (8.2 h + 4.6 h + 10.7 h = 23.5 h; projected 22.9 h); peak GPU memory 13.1 GiB in stage 3 (16.7 GiB in the first epoch of a process) |
| Session limits (molab docs) | a notebook runs at most 12 h; idle notebooks stop after 90 min; persistent `storage/` folder holds at most 1 GB and 15,000 files. The user reports an in-cell heartbeat survived a closed tab. A long **background subprocess** with no running cell is untested, so test it in week 1. **13 Nov, check (d):** a detached process doing a GPU computation every minute ran 2.08 h with no gap above 60 s (126 beats) and was still running; the user confirms the tab was closed during that time. The folder used for job logs is `/marimo/storage`. **15 Nov: it does not survive a new session.** A listing in the session that began at about 08:35 UTC showed nothing from earlier sessions: no heartbeat log of 13 Nov, no job log of 14 Nov, no CENet log of the session before. So nothing on molab's disk is treated as lasting. Nothing a run needs was kept there: the checkpoint and the per-epoch records (`state.json`) are in the checkpoint repo |
| Execution model | a marimo notebook runs one cell at a time. Launch training as a background subprocess logging to a file, checkpoint every epoch to HF, and resume after the 12 h cap |
| Durable storage | private HF repos, 100 GB free private tier. **Measured 13 Nov: the compact data is 22.79 GB.** Budget (computed): compact data 22.3 GB + fp16 expert outputs for router_train and dev (2 × 17.7 GB) = **57.8 GB**; 75.5 GB with a third expert. Final-eval outputs (18.6 GB per expert) are generated on the fly, never stored. **15 Nov, from the exact point counts:** outputs 36.77 GB + 0.48 GB of `lost_pixel` flags, so data + outputs = 60.0 GB of the 100 GB |
| Code | GitHub `binswing/LiDAR_seg_test`. Link GitHub to Claude under claude.ai Settings → Connectors |

HF repos (all private until submission; names in `configs/storage.yaml`):
- `b1nswing/semantickitti-compact` (dataset)
- `b1nswing/lidar-routing-outputs` (dataset: expert log-probabilities)
- `b1nswing/lidar-routing-checkpoints` (model)

Keep the HF token as a molab secret, never in chat or code.

## 4. Data protocol (DECISION)

SemanticKITTI is 64-beam Velodyne HDL-64E scans from KITTI odometry drives, with a semantic label for every point. Sequences 00-10 are labelled; 11-21 are the hidden test set and are never used.

Licence: CC BY-NC-SA (non-commercial). Cite the SemanticKITTI paper (Behley et al., ICCV 2019) and KITTI (Geiger et al., CVPR 2012).

Frames per sequence:

| Seq | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frames | 4541 | 1101 | 4661 | 801 | 271 | 2761 | 1101 | 1101 | 4071 | 1591 | 1201 |

Cross-checks: sequences 0-7 + 9-10 = 19,130 frames (published train size); sequence 8 = 4,071 (published val size).

| Role | Sequences | Frames | Used for |
| --- | --- | ---: | --- |
| expert_train | 0, 1, 2, 3, 4, 5, 7 | 15,237 | training the two experts |
| router_train | 9, 10 | 2,792 | training the router and every learned baseline; fitting per-expert temperatures |
| router_dev | 6 | 1,101 | hyperparameters, both gates, fitting post-hoc calibrators |
| final_eval | 8 | 4,071 | **one** evaluation of every method after everything is frozen |

Leakage rules:
1. Roles are whole sequences (drives), so consecutive near-duplicate frames never cross roles.
2. The router side never sees expert_train frames; a code guard raises if one appears.
3. **No public checkpoints.** All public SemanticKITTI checkpoints train on sequences 0-7, 9 and 10, which include our router and dev sequences.
4. Experts use a fixed schedule, keep the **last** epoch, and run **no validation or test pass during training**. The upstream defaults select the "best" model on sequence 8 and run a final test on it; both are turned off.
5. Data-dependent preprocessing is fitted on the training role of the model being trained: expert class weights on expert_train; router feature normalisation, class weights and temperatures on router_train.
6. Sequence 8 is evaluated once. Range bins, the far subset, metrics and the claim are fixed here before any result exists.
7. Known limitation: some KITTI drives may pass the same streets, so spatial overlap between sequences cannot be ruled out. This is the standard SemanticKITTI caveat; state it in the report.
8. Known limitation (day-1 check b, 12 Nov): router_train (sequences 09, 10) has no bicyclist and no motorcyclist points, and router_dev (sequence 06) has no motorcyclist points. The splits stay as they are (§16, 13 Nov). Baseline 6b (§8) and the seen-class mIoU (§9) exist because of this; state it in the report.

9. Known limitation (measured 14 Nov, §16): in router_train and router_dev no point farther than 50.0 m has a label, while labelled points reach 81.3 m in expert_train and 80.4 m in final_eval. So the router and every learned baseline train and are tuned without labelled points beyond 50 m, and final_eval contains some. Scans themselves reach about 80 m in every role. State it in the report. Measured 14 Nov: 197,829 labelled points of final_eval lie beyond 50 m (0.04% of its labelled points), and 1,634,667 of expert_train (0.09%); so the effect on any metric is small.

Label handling: raw label = lower 16 bits of each `.label` entry. Map it with the standard `learning_map` from the semantic-kitti-api config (MIT) to 0-19, where 0 = unlabeled and ignored. Train ids are 0-18; ignore index 255.

The 19 classes: car, bicycle, motorcycle, truck, other-vehicle, person, bicyclist, motorcyclist, road, parking, sidewalk, other-ground, building, fence, vegetation, trunk, terrain, pole, traffic-sign.

## 5. Experts

### 5.1 Expert 1: voxel model (SpUNet, Pointcept `configs/semantic_kitti/semseg-spunet-v1m1-0-base.py`)

A sparse 3D convolutional U-Net on 5 cm voxels. Upstream recipe:
- Model: SpUNet-v1m1 on input features xyz + intensity (4 channels); channels (32, 64, 128, 256, 256, 128, 96, 96); layers (2, 3, 4, 6, 2, 2, 2, 2); grid 0.05 m.
- Training: batch 12; 50 epochs; AdamW lr 0.002, weight decay 0.005; OneCycleLR (pct_start 0.04, cosine, div_factor 10, final_div_factor 100); AMP; mix_prob 0.8.
- Augmentation: z-rotation, scale 0.9-1.1, flip, jitter (σ 0.005, clip 0.02).
- Loss: class-weighted cross-entropy.
- Test time: 4 rotations (0°, 90°, 180°, 270°).

Required changes (each kept as a patch file):
1. **Split:** train on expert_train only (Pointcept hard-codes `split2seq` in `pointcept/datasets/semantic_kitti.py`).
2. **DECISION, widen the PointClip box.** Upstream clamps every coordinate into x, y ∈ [−35.2, 35.2] m and z ∈ [−4, 2] m in both training and testing. Points outside are not dropped: they are squashed onto the box faces. That blinds the voxel expert beyond about 35 m and on anything more than about 3.7 m above the ground (the sensor is about 1.7 m up), which would hand the router an artificial far-range win. Set the box beyond the sensor range, e.g. (−100, −100, −10, 100, 100, 10), and **assert that no labelled point in expert_train is clamped.** Note the deviation in the report. **13 Nov:** the box is ±1000 m on every axis, which clamps nothing (the packed data cannot hold a coordinate beyond 327 m); `scripts/data_extent.py` checks it on the data (§16).
3. **No validation, no test on seq 08, last checkpoint:**
   - `evaluate=False`;
   - remove the default `PreciseEvaluator` hook, which runs a full test on the val split (seq 08) after training;
   - save a checkpoint every epoch to HF, with resume support for the 12 h cap (`scripts/train_spunet.py`: upstream's own checkpoint file, uploaded after every epoch; a session continues only a checkpoint of the same recipe).
4. **Class weights refit on expert_train:** upstream weights equal `−ln(f_c)`, where f_c is the class frequency among labelled points. This reproduces the hard-coded list to within 1.5% (fitted scale 1.009). Recompute f_c on expert_train with the same formula.
5. **Test time:** no test-time augmentation; save per-point **fp16 log-probabilities (N × 19) in the original scan point order** instead of the argmax. **13 Nov:** one forward pass per scan through upstream's validation path, in full precision; every point takes the output of its 5 cm voxel (§16).
6. **Imports:** `pointcept/models/__init__.py` hard-imports every model family, some of which need compiled ops (pointops etc.); trim it to SpUNet. `pointcept/datasets/utils.py` hard-imports `torch_scatter.scatter_min` (PyPI has only a source build). Replace it with `torch.Tensor.scatter_reduce(..., reduce="amin")`, or build torch_scatter with nvcc.
7. **Batch 12 on one GPU:** expected to fit in 96 GB; the timing run confirms it. Keep the learning rate, since the total batch is unchanged.

Compute estimate: MMDetection3D's MinkUNet34 (spconv, AMP, 36 epochs) took 16 A100-hours for 68.3 val mIoU, about 12.7 A100-hours on our split. Pointcept's recipe runs 50 epochs. Expect one to two 12 h molab sessions (an estimate). **The week-1 one-epoch timing run decides.** If the projected time exceeds 24 h, propose fewer epochs and ask before running. **Measured 14 Nov:** 6.1 min for epoch 1, projecting 5.2 h for 50 epochs (§3), so the upstream schedule is kept.

### 5.2 Expert 2: range-image model (CENet, `github.com/huixiancheng/CENet`)

The scan is unrolled into a 64 × 2048 image, one pixel per laser direction (vertical field of view +3° to −25°), and segmented with a 2D CNN. Upstream recipe:
- Model: ResNet-34-style backbone ("res" pipeline), Hardswish activations, 3 auxiliary heads.
- Loss: class-weighted cross-entropy (`w = 1/(f_c + 0.001)`) + 1.5 × Lovász-Softmax + boundary loss, on the main output and on each auxiliary head (auxiliary weight 1.0).
- Optimizer: SGD, momentum 0.9, weight decay 1e-4, batch 6.
- Three-stage curriculum, each stage with a cosine lr from 0.01 to 1e-4 and 1 warm-up epoch (15 Nov: upstream's stage 1 runs two such cycles of 50 epochs each, `first_cycle: 50`; stages 2 and 3 run one):
  - 64 × 512 for 100 epochs (`senet-512.yml`);
  - 64 × 1024 for 30 epochs (`senet-1024p.yml`);
  - 64 × 2048 for 30 epochs (`senet-2048p.yml`).
- Post-processing: KNN label voting (k = 7).

Required changes (patch file):
1. **Split:** train = expert_train; disable the per-epoch validation and `_valid_best` saving; stages 2 and 3 initialise from the previous stage's **last** checkpoint (upstream loads `SENet_valid_best`).
2. **Class weights:** recompute the `content` frequencies on expert_train.
3. **Compatibility:** `np.float` → `np.float32` in `common/laserscan.py` (this is on the training path and crashes on NumPy ≥ 1.24); `torch.load(..., weights_only=False)`.
4. **Per-point probabilities:** upstream outputs only labels (argmax then KNN vote). Replace with a soft KNN that averages the softmax of the k = 7 nearest pixels, using the upstream KNN search window and range cutoff, so every point gets its own distribution. Points that share a pixel with a closer point would otherwise inherit that point's prediction.
5. **Extra router feature:** a per-point `lost_pixel` flag, set when a closer point occupies the point's pixel.
6. **Output:** fp16 log-probabilities (N × 19) in the original scan point order.

**15 Nov:** pinned at commit `9a84103` (upstream main, 28 Mar 2023); items 1-6 are implemented in `experts/cenet.patch`, `experts/cenet.py`, `scripts/train_cenet.py` and `scripts/dump_cenet.py` (details in §16 and `experts/README.md`). **16 Nov:** trained, 160 of 160 epochs (run `cenet-v1`, finished 16 Nov 07:43 UTC; §16).

Compute: the CENet paper trained on a single RTX 3060/3090; time per epoch is unknown, so the week-1 timing run measures it. **Measured 15 Nov:** 22.9 h projected for the three stages (§3), below the 24 h limit used for SpUNet, so the upstream schedule is kept; it needs two or three molab sessions.

### 5.3 Expert outputs (DECISION)

- One file per frame per expert: `logp` fp16, shape (N, 19), the log of the expert's per-point class distribution, in original `.bin` point order. Log-probabilities equal logits up to a per-point constant, so `softmax(logp / T)` behaves like temperature-scaled logits.
- Stored for router_train and router_dev only (35.5 GB for 2 experts). Final_eval outputs are generated in the final-evaluation session and not stored.
  - **15 Nov, how they are stored:** per expert, shards of up to 100 consecutive frames of one sequence (`.npz`, not compressed, about 0.46 GB each; 41 shards), each with a `.json` description (frames, point counts, sha256), plus `source.json` (the checkpoint) and `manifest.json`. One expert folder holds the outputs of one checkpoint. Restoring writes the stored float16 values back bit for bit. Code: `protocol/dump_store.py`, `scripts/pack_dumps.py`, `scripts/restore_dumps.py`. Size from the exact point counts (349,113,723 in router_train, 134,652,688 in router_dev): 18.38 GB per expert, 36.77 GB for two, plus 0.48 GB for CENet's `lost_pixel` flags.
  - **15 Nov:** SpUNet's outputs are stored (41 shards, 18.38 GB) and the repo's copy is bit for bit what was written (§16). A session that needs outputs takes them from the repo (`scripts/restore_dumps.py`, or `--reuse-stored` of the output scripts); it does not compute them again.
  - **16 Nov:** CENet's outputs are stored too (41 shards, 18.87 GB, verified bit for bit; §16). The outputs repo now holds both experts for router_train and router_dev: 37.25 GB.
- **Alignment test:** both experts' N equals the scan's point count, and each expert's argmax accuracy against the labels is far above chance on 10 sample frames.
- One expert seed each, because of cost. Expert variance is not measured; state this as a limitation.

## 6. Pre-registered claim and gates (DECISION, fixed 9 Nov 2026)

**Primary claim:** the router's overall 19-class mIoU beats the stacking baseline (same experts, same inputs) on router_dev and on final_eval.

**Which stacking (changed 13 Nov, §16):** "stacking" in this claim is whichever of baseline 6 and baseline 6b (§8) has the higher mean router_dev mIoU over seeds 0, 1, 2. That variant is fixed at Gate 2 and is also the one compared on final_eval. Both variants are always reported. Before this change the claim named baseline 6 alone. **Status 17 Nov (§16):** all three seeds of both are run. Baseline 6: 54.9, 55.2, 55.1%, mean 55.1%, range 0.3. Baseline 6b: 54.9, 54.8, 54.9%, mean 54.9%, range 0.1. On these numbers the variant is baseline 6, by 0.2 points, which is less than its own seed range. The means are taken from values printed to 0.1; the Gate 2 table is computed from the stored reports.

Decision rule: `mean(router) − mean(stacking) > max(range_router, range_stacking)`, where `range` = max − min over seeds {0, 1, 2}.

**Second comparison (added 17 Nov 2026 with the user's agreement, §16; fixed before any router was written or trained):** the router against the best baseline of any kind: among baselines 1 to 7 of §8 (each stacking variant, and baselines 2 and 3 both with and without temperatures), the one with the highest mean router_dev mIoU at Gate 2. That baseline is fixed at Gate 2 and is also the one compared on final_eval. The rule is the same, `mean(router) − mean(baseline) > max(range_router, range_baseline)`; a baseline that has no seeds has range 0. It is reported beside the primary result and replaces nothing: the primary claim and its rule stay as registered. Reason: with seed 0 both stacking baselines scored below the best single expert (54.9% against 61.2%), so the primary rule alone would be passed by a router that merely matched plain averaging (63.6%).

**Secondary results** (always reported, never promoted to the headline):
- (S1) mIoU on points ≥ 30 m;
- (S2) ECE (15 bins), NLL and Brier, before and after post-hoc calibration;
- (S3) the mIoU drop when half of the 64 laser rows are removed at test time;
- (S4, added 13 Nov, §16) mIoU over the 17 classes that have points in router_train, shown beside the 19-class mIoU for every method.

**Gate 1, Sun 22 Nov** (router_dev). Report each expert, mean of probabilities, mean of log-probabilities, the oracle ceiling and a one-seed stacking run.
- Continue if oracle − best single ≥ about 3 mIoU **and** averaging or stacking beats the best single expert.
- Otherwise train the weaker expert longer, or swap CENet for a BEV expert.
- **Status 17 Nov:** measured on router_dev without any training (§16): oracle − best single = +10.4 mIoU points (71.6% against SpUNet's 61.2%), and the mean of probabilities beats the best single expert by +2.5 (63.6%). Both conditions for continuing hold on these numbers. With the fitted temperatures (§7) the same two numbers are +10.2 and +2.1. **The one-seed stacking run (17 Nov, §16): baselines 6 and 6b both reach 54.9% mIoU, 6.3 points below the best single expert.** So the gate's condition holds through averaging, not through stacking: everything the gate asks for is reported, and by its rule the project continues. What the weak stacking result means for the primary claim was put to the user, who agreed on 17 Nov to the second comparison above (§16).

**Gate 2, Sun 29 Nov** (router_dev): apply the primary rule.
- If it fails, the report becomes an honest negative result with full ablations, and final_eval still runs once for all methods.
- Do not switch the headline to a secondary metric.

## 7. Router (the contribution)

Fused prediction for point i, over experts k = 1..K (K = 2):

    p_i(c) = Σ_k w_ik · softmax(logp_ik / T_k)_c,   w_i = softmax(g(s_i))

**Inputs s_i** (each z-scored with statistics fitted on router_train):
- per expert: max probability, entropy, top-1 minus top-2 margin (all on `softmax(logp/T_k)`);
- pair: argmax disagreement (0/1) and Jensen-Shannon divergence between the two distributions;
- geometry: range r = √(x² + y² + z²); elevation angle atan2(z, √(x² + y²)); intensity; local density = ln(1 + number of points in the same 0.5 m voxel) (DEFAULT);
- range expert: `lost_pixel` flag.
- **17 Nov:** these are 13 numbers per point, implemented in `router/features.py` (exact definitions in its header; choices in §16). Their mean and standard deviation on router_train are computed by `scripts/fit_feature_stats.py` and kept in the checkpoint repo as `router/feature_stats.json` (computed 17 Nov; the table is in §16).

**Model g:** MLP d → 64 → 64 → K with ReLU (DEFAULT, about 5k parameters).

**Per-expert temperatures T_k:** fitted on router_train by NLL (LBFGS) with the experts frozen, then fixed during router training. **17 Nov:** implemented in `router/temperature.py` and `scripts/fit_temperatures.py`: every labelled point of router_train, plain mean NLL, LBFGS on ln T from T = 1; the result is tied to the experts' checkpoints and kept in the checkpoint repo as `router/temperatures.json` (§16). **Fitted 17 Nov: T = 2.2083 for SpUNet and 1.9372 for CENet** (both experts were too sure of themselves).

**Loss:** `L = L_seg + λ_r · L_route + λ_b · L_bal`
- `L_seg`: class-weighted cross-entropy on `ln p_i` (weights `−ln f_c` from router_train) plus Lovász-Softmax on `p_i`, per frame.
- `L_route = KL(q_i ‖ w_i)`, with detached targets `q_ik ∝ softmax(logp_ik/T_k)_{y_i}^{1/τ}`. These route towards the expert that gave the true class more probability, and are near-uniform when the experts tie. Unlabeled points are skipped.
- `L_bal = Σ_b max(0, h_floor − H(mean_{i∈b} w_i))` over the 5 range bins, with `h_floor = 0.5 · ln K` (DEFAULT) and `λ_b = 0.1` (DEFAULT). This stops the router collapsing onto one expert inside a distance band.

**Training (DEFAULT):** AdamW lr 1e-3, weight decay 1e-4, cosine schedule, 20 epochs over router_train, 4 whole frames per batch, last epoch kept, seeds 0, 1, 2.

**Grid on router_dev:** λ_r ∈ {0.1, 0.5, 1} × τ ∈ {0.25, 1} = 6 configurations × 3 seeds = 18 runs. Choose the configuration with the best mean dev mIoU.

**Post-hoc calibration head** (after the router is frozen):

    T(r, density) = softplus(MLP 2 → 16 → 1) + 0.05,   p_cal ∝ p^(1/T)

Fitted by NLL on router_dev (optionally plus a soft-binned ECE penalty). It preserves the argmax, so it never changes mIoU.

**OPEN (decide by Sun 22 Nov): neighbourhood context.** AMVNet's head uses 15 nearest neighbours; our router is per-point. Recommendation: add the mean and max of each expert's probabilities over the 15 nearest neighbours as an optional input, given **equally** to the router, stacking and AMVNet-style baselines, with "per-point vs neighbourhood" as an ablation. Compute it on the GPU on the fly; storing it would break the 100 GB budget.

## 8. Baselines (same experts, same splits)

Learned baselines train on router_train, are tuned on router_dev, and run 3 seeds.

1. **Single expert** (voxel, range).
2. **Mean of probabilities.**
3. **Mean of log-probabilities** (equivalent to mean of logits).
4. **Class-wise static weights:** `p(c) ∝ Σ_k a_kc · p_k(c)`, with a softmax over experts per class, fitted by NLL.
5. **Global learned weights:** one softmax weight per expert, fitted by NLL.
6. **Stacking MLP (key control):** input = both experts' log-probabilities (38 values) + **every router input**. MLP d → 128 → 128 → 19; same L_seg, optimizer, epochs and seeds as the router; parameter count reported. It has at least the router's capacity, so a router win cannot come from size.
   - **6b, residual stacking (added 13 Nov, §16):** `logits = mean_k(logp_k) + MLP(x)`, with the same inputs, MLP shape, L_seg, optimizer, epochs and seeds as baseline 6. The MLP's last layer starts at zero, so training starts from baseline 3. Unlike baseline 6, it can still output a class that has no point in router_train (bicyclist, motorcyclist), so it is not handicapped on those classes. The primary rule (§6) uses the better of 6 and 6b on dev.
   - **17 Nov, how 6 and 6b are implemented** (`router/models.py`, `router/losses.py`, `router/training.py`, `scripts/train_stacking.py`; choices in §16): the 38 log-probabilities are `ln softmax(logp_k / T_k)`, and they and the 13 router inputs are each standardised with the mean and standard deviation of router_train, giving 51 inputs and 25,619 parameters; 6b adds the network to `mean_k ln softmax(logp_k / T_k)`.
   - **17 Nov, result with seed 0 (§16):** 6b does not do what this item hoped. Trained on router_train, where bicyclist and motorcyclist never occur, both 6 and 6b learn never to predict bicyclist (IoU 0.0 on router_dev, against 73.8% and 77.2% for the experts): the added network is free to push that class down, and every training point rewards it.
   - **17 Nov, all three seeds (§16):** the same in every run. Bicyclist has IoU 0.0 in all six runs, and no run reaches the best single expert: the six router_dev mIoU values lie between 54.8% and 55.2%, against 61.2% for SpUNet.
7. **AMVNet-style refinement** (Liong et al. 2020, simplified):
   - points whose two probability vectors have cosine similarity < 0.85 go to a point head; all other points use the renormalised geometric mean √(p_1 · p_2);
   - the point head sees both experts' probabilities, xyz and intensity, plus the probabilities and relative positions of 15 nearest neighbours through a shared MLP and max-pool, then a fully connected layer → 19 classes.
8. **Calibration baselines** (post-hoc, fitted on router_dev, applied to every method): global temperature scaling; DeptS depth-aware scaling, re-implemented from Calib3D's `calib_model.py` (Apache-2.0, credited; its own ECE default is 10 bins, so use our metric code with 15 bins for every method).
9. **RPVNet:** a quoted published number only. It is not comparable (different training data, joint training).

## 9. Metrics (exact definitions; all in our own `eval/` code)

- **Points scored:** every point whose mapped label ≠ 0. The prediction is the argmax of the method's distribution.
- **mIoU:** accumulate one confusion matrix over all points of the split, not per-frame averages.
  - `IoU_c = TP / (TP + FP + FN)`.
  - mIoU = mean over classes with at least one ground-truth point in that split or bin; other classes are reported as "n/a", never 0.
- **Range-bin mIoU:** the same, restricted to points whose 3D distance lies in [0, 10), [10, 20), [20, 30), [30, 40) or [40, ∞) m. The far subset (S1) is r ≥ 30 m.
- **Per-class IoU** for every class.
- **Seen-class mIoU (S4):** mIoU over the 17 classes that have at least one point in router_train (all but bicyclist and motorcyclist), with the same "n/a" rule. It shows how much of a gap between methods comes from the two classes the router side never trains on.
- **ECE:** 15 equal-width bins on confidence (max probability) over all scored points: `Σ_b (n_b / N) · |accuracy_b − confidence_b|`.
- **NLL:** mean `−ln p(y)`, with p clamped at ≥ 1e-12.
- **Brier:** mean `Σ_c (p_c − 1[c = y])²`.
- **Oracle ceiling:** per point, take the expert with the larger `p_k(y)` and score its argmax. Also report the "either expert right" upper bound.
- **Gap closed:** `(mIoU_method − mIoU_best_single) / (mIoU_oracle − mIoU_best_single)`.
- **Seeds:** mean and range over seeds 0, 1, 2.
- **Block bootstrap** (secondary): 1,000 resamples of contiguous 50-frame blocks, giving a 95% CI for router − stacking mIoU.
- **Cost:** router and baseline parameter counts; added latency per frame on the molab GPU (batch 1, median of 100 frames after 10 warm-up frames, with and without the experts); peak GPU memory.
- **Calibration comparisons happen on final_eval only**, because calibrators are fitted on router_dev.
- **Blind spots to discuss in the report:** mIoU weights rare classes like common ones; per-point scores ignore object-level errors; ECE depends on the binning; one expert seed.

## 10. Experiment matrix

| RQ | Question | Comparison | Split | Metrics |
| --- | --- | --- | --- | --- |
| RQ1 (primary) | Does routing beat fixed and learned fusion? | router vs baselines 1-7 | dev (Gate 2), final_eval (once) | mIoU, per-class IoU, gap closed, bootstrap CI |
| RQ2 | Which parts matter? | router without L_route (λ_r = 0); without L_bal; without geometry inputs; without uncertainty inputs; T_k = 1; τ sweep; per-point vs neighbourhood | dev | mIoU, 3 seeds |
| RQ3 | Where does routing help or hurt? | all methods by range bin and class; mean routing weight vs range per class | final_eval | range-bin mIoU, per-class IoU, plots |
| RQ4 | Is the fused output well calibrated? | every method before and after global temperature, DeptS and our calibration head | final_eval | ECE, NLL, Brier, reliability diagrams |
| RQ5 | Robust to a sparser sensor? | half of the 64 laser rows removed (rows assigned by elevation angle over +3° to −25°); experts re-run, nothing retrained | final_eval | mIoU drop vs full input |
| RQ6 | What does it cost? | router vs stacking vs AMVNet-style | molab GPU | parameters, latency, memory |

## 11. Schedule (Mon 9 Nov to Sun 13 Dec)

**Week 1, 9-15 Nov: setup, data, code, timing**
- **Day 1, setup:**
  - link GitHub; HF account, token as a molab secret, create the three repos;
  - scaffold the repo (§13) with split tests; commit `docs/PLAN.md`.
- **Day 1, checks:**
  - (a) list the members of both zips to confirm paths (expected `dataset/sequences/SS/velodyne/NNNNNN.bin` and `.../labels/NNNNNN.label`);
  - (b) class counts per sequence from the 179 MB label zip, flagging any class absent from seq 06 or from 09-10. This feeds the data card: source, licence, collection, counts, class distribution, example scans, near-duplicate consecutive frames, city-only bias;
  - (c) a 70 GB disk test;
  - (d) a background-subprocess survival test (no running cell, tab closed, more than 2 h);
  - (e) install check: spconv, torch_geometric, timm, addict; Pointcept imports after trimming.
  - **Status 13 Nov:** (a) to (e) are done; results in §16.
- **Days 2-3:**
  - data pipeline (§12): pilot on seq 04, verify restored frames against the originals, then sequences 00-10 to HF; the on-disk split test passes;
  - `eval/` metrics with tests on dummy outputs.
  - **Status 13 Nov:** done. Sequences 00-10 are packed, uploaded, restored and checked on molab, the on-disk split test passes, and the metrics are written (§16).
- **Days 3-4:** expert patches (§5); dump-alignment test on 10 frames.
  - **Status 15 Nov:** done for both experts. Each ran on molab on the real data and passed the alignment test on 10 `router_dev` frames (§16).
- **Fri 13 Nov:** one-epoch timing run for each expert, then propose full schedules. **Ask before the long runs.**
  - **Status 15 Nov:** SpUNet timed (6.1 min per epoch), schedule approved by the user, and the full 50 epochs trained (finished 15 Nov, 00:58 UTC). CENet timed (22.9 h projected for its three stages); schedule: upstream's 100 + 30 + 30 epochs as a background job over two or three sessions; the user started it on 15 Nov and it finished on 16 Nov, 07:43 UTC.
- **Weekend:** voxel expert full run, checkpointing every epoch. If molab allows a second GPU notebook, start CENet stage 1 in parallel.
  - **Status 16 Nov:** both experts are trained (voxel expert 15 Nov, CENet 16 Nov).
- **Reading:** RPVNet and AMVNet in full (RPVNet's comparison against plain ensembles is needed for related work).

**Week 2, 16-22 Nov: experts and Gate 1**
- Finish both experts; dump router_train and router_dev outputs to HF; fit T_k.
  - **Status 17 Nov:** everything Gate 1 asks for is measured on router_dev (§16): SpUNet 61.2% mIoU, CENet 54.6%, mean of probabilities 63.6% (63.3% with T_k), mean of log-probabilities 62.5% (62.2%), oracle 71.6% (71.4%). Stacking over seeds 0, 1, 2: baseline 6 mean 55.1% (range 0.3), baseline 6b mean 54.9% (range 0.1). A second pre-registered comparison was added on 17 Nov (§6). Next: the router (waits for the user's go) and the neighbourhood question.
- Baselines 1-3 + oracle + a one-seed stacking run → **Gate 1, Sun 22 Nov.**
- Decide the OPEN neighbourhood question.
- If strong, pitch the instructor for compute support.

**Week 3, 23-29 Nov: router and Gate 2**
- Baselines 4-8; router grid (18 runs); ablation code ready.
- **Gate 2, Sun 29 Nov.**

**Week 4, 30 Nov-6 Dec: results locked**
- Freeze every configuration.
- **final_eval once** for all methods (Mon-Tue).
- RQ2 ablations on dev; RQ4 calibration; RQ5 sparse input; RQ6 cost.
- Error analysis and figures: routing weight vs range, reliability diagrams, qualitative scans (successes and failures).

**Week 5, 7-13 Dec: report and submission**
- LNCS report on Overleaf.
- README with reproduction order.
- Release checkpoints (make the checkpoint repo public under NC terms, or give the grader access); the data repo stays private.
- AI-use disclosure.
- **Submit Sun 13 Dec.**

**If time slips, cut in this order:** RQ5 → neighbourhood ablation → class-wise static weights → fewer grid points (fix τ = 0.25). Never cut stacking, the seeds or the single final evaluation.

## 12. Data pipeline (KITTI → Hugging Face)

1. Register at cvlibs.net (KITTI) and accept the terms. Use the Velodyne download link (`data_odometry_velodyne.zip`) and the SemanticKITTI labels (`data_odometry_labels.zip`, 179 MB, from semantic-kitti.org). The calibration zip is not needed (LiDAR only, single scans).
2. On molab, open the 84.79 GB zip **remotely with HTTP range requests** (e.g. fsspec HTTP file + `zipfile`), and read only members of sequences 00-10 (about half the archive). Nothing is downloaded beyond those members.
3. Compact format (DECISION):
   - int16 xyz in centimetres (1 cm, far finer than the 5 cm voxels); assert |coordinate| < 327 m;
   - uint8 intensity = round(255 · remission);
   - uint8 mapped label 0-19;
   - stored as per-sequence shards of up to 500 frames (`.npz` with the arrays plus per-frame offsets, frame ids and point counts);
   - each shard has a small `.json` beside it (frames, point counts, sha256, largest rounding error) and the repo has a `manifest.json` listing every shard; code: `protocol/compact.py`;
   - 54 shards, 22.79 GB (measured 13 Nov; estimated 22.3 GB).
4. Verify:
   - restored point counts equal the originals for every frame;
   - maximum xyz error ≤ 0.5 cm on the sequence 04 pilot. This holds exactly for the stored integers. A restored `.bin` is float32, whose own rounding can add up to 0.0015 cm, so restored files are checked against 0.5015 cm (§16, 13 Nov);
   - labels identical after mapping.
5. Upload to `b1nswing/semantickitti-compact` (private): one commit per shard, holding the shard and its `.json`. `manifest.json` also lists the points per class of every sequence, which must equal day-1 check (b).
6. A per-session restore script writes KITTI layout (`dataset/sequences/SS/velodyne/*.bin` float32 x, y, z, remission and `labels/*.label` uint32) to local disk for the upstream code. A restored `.label` holds `learning_map_inv[class]`, a raw label that upstream code maps back to the same class; instance ids are not kept. Restoring everything writes 57 GB (it took 109 s on 13 Nov), so a session restores only the roles it needs (`--roles`) and deletes each shard once restored. If the day-1 disk test fails at 70 GB, use an in-RAM loader instead (160 GiB RAM holds the 22 GB set).

## 13. Repository blueprint (build from scratch)

```
docs/PLAN.md                          this file
README.md                             protocol, claim, method, baselines, metrics, gates, compute, data access, reuse table, how to reproduce
pytest.ini                            pythonpath = . ; testpaths = tests
requirements.txt                      torch==2.11.0 (preinstalled), spconv-cu126==2.3.8, numpy, pyyaml, pytest, huggingface_hub, fsspec, aiohttp, torch_geometric, timm, addict
.gitignore                            results/*, data/raw|packed|dumps, *.bin *.label *.npy *.npz *.pth *.pt *.ckpt *.safetensors *.zip, .env, *token*
configs/semantickitti_classes.yaml    learning_map (semantic-kitti-api, MIT), 19 class names, ignore_index 255
configs/metrics.yaml                  num_classes 19, range_bins [0,10,20,30,40,inf] (3D distance), far 30, ece_bins 15, seeds [0,1,2], miou_over classes_present
data/splits/semantickitti.yaml        §4 table: frames_per_sequence, roles → sequences + expected_frames, unused 11-21
data/splits/semantickitti_<role>.txt  one "SS/NNNNNN" per line (23,201 lines in total)
protocol/splits.py                    frames(role), sequences(role), role_of(seq), check_not_expert(frames) → raises ProtocolError, check_on_disk(root, role)
protocol/compact.py                   the compact data format of §12: encode, decode, shards (added 13 Nov)
protocol/class_weights.py             class frequencies and loss weights per role, from data/class_counts.json (added 13 Nov)
protocol/dumps.py                     the expert output format of §5.3 and its checks (added 13 Nov)
protocol/dump_store.py                the shards the expert outputs are stored in on HF (added 15 Nov)
data/class_counts.json                points per label for every sequence, from day-1 check (b) (added 13 Nov)
configs/storage.yaml                  the three private HF repos (added 13 Nov)
scripts/hf_store.py                   upload, download and access check for those repos (added 13 Nov)
scripts/make_splits.py                writes the lists; --check fails on drift; --root also checks scans and labels on disk
scripts/pack_data.py, restore_data.py §12
scripts/molab/                        environment probes (record the hardware); job.py runs a long command as a background job (added 14 Nov)
experts/pointcept.patch, cenet.patch, README.md (what changed and why)
experts/upstream.py                   pinned upstream commits; clone and apply the patch (added 13 Nov)
experts/spunet.py                     every config difference from upstream SpUNet, the session hook, the per-point output path (added 13 Nov)
experts/cenet.py                      every config difference from upstream CENet, the stage table, the soft KNN and the lost-pixel flag (added 15 Nov)
scripts/train_cenet.py, dump_cenet.py range expert: three-stage training with resume and a timing mode, outputs (added 15 Nov)
scripts/eval_expert.py                scores one expert's stored outputs on router_train or router_dev with eval/metrics.py (added 15 Nov)
scripts/run_history.py                every finished epoch of a training run from its state.json, local disk against checkpoint repo (added 15 Nov)
scripts/pack_dumps.py, restore_dumps.py   expert outputs to and from the private outputs repo, with a bit-for-bit comparison (added 15 Nov)
scripts/train_spunet.py, dump_spunet.py, check_dumps.py, data_extent.py   voxel expert: training with resume, outputs, alignment test, clip-box check (added 13 Nov)
router/                               features, temperature fitting, router, baselines, losses, training
router/fusion.py                      baselines 2 and 3: mean of probabilities, mean of log-probabilities (added 16 Nov)
router/temperature.py                 T_k of §7: the fit and the NLL (added 17 Nov; needs torch)
router/features.py                    the 13 router inputs of §7, their statistics and the standardising (added 17 Nov; needs torch)
router/losses.py, models.py, training.py   L_seg (weighted cross-entropy + Lovász-Softmax), the stacking baselines 6 and 6b, the training loop (added 17 Nov; need torch)
router/data.py, files.py              one scan with labels and both experts' outputs; the fitted files and the checks that tie them to checkpoints (added 17 Nov)
scripts/fit_temperatures.py           fits T_k on router_train and stores it in the checkpoint repo (added 17 Nov)
scripts/train_stacking.py             trains baseline 6 or 6b on router_train, scores it on router_dev, stores the run with the checkpoints (added 17 Nov)
scripts/fit_feature_stats.py          mean and standard deviation of the router inputs on router_train (added 17 Nov)
scripts/eval_fusion.py                both experts, baselines 2-3, oracle and "either right" on a router-side split, with the Gate 1 numbers (added 16 Nov)
eval/metrics.py                       §9
tests/test_splits.py, test_metrics.py, test_dumps.py (plus test_compact.py, test_configs.py, test_class_counts.py, test_class_weights.py, test_data_extent.py, test_experts.py, test_spunet.py, test_cenet.py, test_molab_*.py, test_eval_expert.py, test_run_history.py, test_dump_store.py, test_fusion.py, test_temperature.py, test_features.py, test_stacking.py)
results/                              git-ignored; every reported number is produced here by a script
```

Tests that must exist and pass:
- **Splits:**
  - roles disjoint by sequence and by frame;
  - the union of roles is exactly 00-10;
  - frame counts 15,237 / 2,792 / 1,101 / 4,071, and 19,130 for the standard train set;
  - checked-in lists match the YAML;
  - router-side roles hold no expert frames, and the guard raises on an injected `07/000000`;
  - on-disk counts when `SEMANTICKITTI_ROOT` is set.
  - **Mutation check:** moving sequence 7 into router_train must make the suite fail (verified in the planning session: 6 tests failed).
- **Metrics:**
  - perfect one-hot predictions give mIoU 1, ECE 0 and NLL 0;
  - a hand-computed 3-class confusion example;
  - an absent class gives "n/a";
  - a known ECE example;
  - a uniform distribution gives Brier 1 − 1/19;
  - the oracle is ≥ each expert;
  - range binning by 3D distance.
- **Dumps:** N matches the scan; finite values; `exp(logp)` rows sum to 1 ± 1e-3; the sample argmax accuracy is sane.

## 14. Risks and fallbacks

| Risk | Fallback |
| --- | --- |
| An expert trains slower than estimated | the timing run decides; fewer epochs or a smaller SpUNet (ask first) |
| molab 12 h cap, fair use, availability | checkpoint every epoch to HF and resume; backups: the instructor's compute offer or another free GPU service |
| A background job dies when no cell is running | keep a cell running (the heartbeat pattern survived), or split jobs into sessions under 12 h |
| Disk smaller than about 70 GB | in-RAM loader from the compact shards |
| Dependency breakage (torch 2.11, NumPy ≥ 1.24) | the patches in §5; build torch_scatter with nvcc 13.3 |
| PointClip clamping (§5.1 item 2) | widened box plus an assertion that no point is clamped |
| Upstream evaluation touching seq 08 | `evaluate=False`, no `PreciseEvaluator`, CENet validation off (§5) |
| Expert outputs misaligned with points | dump-alignment test (§5.3) before any fusion work |
| The 100 GB HF cap | compact data, fp16 outputs, final_eval outputs and neighbourhood features computed on the fly |
| Rare classes absent from dev seq 06 | "n/a" rule, block bootstrap, and a stated limitation |
| Bicyclist and motorcyclist absent from router_train, so plain stacking can never predict them | splits kept; residual stacking (6b) as a control that is not handicapped; seen-class mIoU (S4) beside the headline |
| Experts too similar (Gate 1 fails) | train the weaker one longer, or swap CENet for a BEV expert |
| Router does not beat stacking (Gate 2 fails) | honest negative result with ablations; secondary results still reported |
| Overclaiming novelty | use the positioning below; never claim "first" |
| AI coding policy | ask the instructor; disclose |

### Positioning against prior work (for Intro and Related work)

- **AMVNet** (Liong et al., arXiv 2012.04934):
  - late fusion of independently trained range-view and BEV networks;
  - only points where they disagree (cosine similarity < 0.85, about 10% on SemanticKITTI) get a point head that uses scores, xyz, intensity and 15-neighbour context; others use the geometric mean;
  - SemanticKITTI val: RV 59.6, BEV 58.9, ensemble 62.6, AMVNet 65.2;
  - no calibration and no oracle analysis.
- **LiMoE** (Xu et al., arXiv 2501.04004): a per-point softmax gate over the logits of range, voxel and point backbones, which are fine-tuned, in a pretraining paper. It has no routing or balance loss, range is not a gate input, and SemanticKITTI is reported only at 1% labels, where averaging tied the gate.
- **RPVNet** (Xu et al., ICCV 2021): gated fusion of range, point and voxel *features* inside one jointly trained network.
- **Calib3D / DeptS** (Kong et al., arXiv 2403.17010): depth-aware temperature scaling for single 3D models; our calibration baseline.
- **Point-MoE** (Chen et al., arXiv 2505.23926): mixture-of-experts layers inside one backbone, for multi-dataset training.
- **Our contribution:** an explicit routing objective (oracle-target KL plus a per-range-bin balance term) for soft late fusion of frozen heterogeneous LiDAR experts, conditioned on range and density. It is trained on sequences the experts never saw and evaluated with oracle-gap and calibration analysis.
- **Do not claim:** "first LiDAR mixture of experts", "first late fusion", or frozen experts as a difference from AMVNet.

## 15. Kickoff prompt for Claude Code (paste as Project instructions or first message)

```text
You are my research engineer for a CO3133 Deep Learning project, due Sun 13 Dec 2026 (English LNCS report + code + checkpoints). The full plan is docs/PLAN.md: read it before every task and follow it; it overrides anything else. Work step by step, stop after each task and show me what you did, ask before downloading large data or starting any run longer than about 1 hour, and never invent results: every number must come from a script you ran. Be concise and briefly explain LiDAR/ML terms the first time (I am new to LiDAR). Never change the data protocol, the pre-registered claim or the metric definitions without asking me and logging the change in PLAN.md §16.

PROJECT: per-point expert routing for LiDAR semantic segmentation on SemanticKITTI. Two frozen experts trained from scratch: SpUNet (voxel, Pointcept) and CENet (range image). A small router outputs per-point weights over the experts, trained with L_seg + lambda_r KL(q||w) + lambda_b per-range-bin balance loss (PLAN §7).

PROTOCOL: experts train on seqs 0-5,7 (15,237 frames); router trains on 9,10 (2,792); dev = 6 (1,101); final eval = 8 (4,071), used once. No public checkpoints. Experts: fixed schedule, last epoch, no validation or test pass during training. Preprocessing fitted on the training role only. Range = 3D distance; bins 0-10,10-20,20-30,30-40,40+ m.

CLAIM: primary = overall 19-class mIoU, router vs stacking with identical inputs (the better of plain and residual stacking on dev); win if mean difference > max seed range (3 seeds). Second comparison (added 17 Nov): router vs the best baseline of any kind on dev, same rule, reported beside the primary one. Gate 1 Sun 22 Nov, Gate 2 Sun 29 Nov (PLAN §6).

MUST-KNOW FIXES: widen Pointcept's PointClip (upstream clamps points to +-35.2 m and z in [-4, 2] m) and assert nothing is clamped; Pointcept evaluate=False and remove the PreciseEvaluator hook (it tests on seq 08); CENet validation off and later stages load the last checkpoint; refit class weights on expert_train (Pointcept: -ln f; CENet: 1/(f+0.001)); no TTA; dump fp16 log-probabilities per point in original point order (CENet via soft KNN plus a lost_pixel flag); CENet np.float -> np.float32 and torch.load(weights_only=False); trim Pointcept model imports and replace torch_scatter.scatter_min.

ENVIRONMENT: molab, RTX PRO 6000 Blackwell 96 GB (sm_120), 20 CPUs, 160 GiB RAM, torch 2.11.0+cu130 (never change its version or CUDA build; install only with scripts/molab/install.py), nvcc 13.3, spconv-cu126 2.3.8 verified. Sessions max 12 h; only 1 GB persists, so data, outputs and checkpoints live in private Hugging Face repos (100 GB; budget about 58 GB); HF token in molab secrets. Run long jobs as background subprocesses with per-epoch checkpoints and resume. Code: GitHub binswing/LiDAR_seg_test.

FIRST TASKS (PLAN §11, week 1): (1) scaffold the repo and the split tests exactly as in PLAN §13; (2) day-1 checks (a)-(e); (3) data pipeline pilot on seq 04, then seqs 00-10 to HF; (4) eval metrics with tests; (5) expert patches and the dump-alignment test; (6) one-epoch timing run per expert, then propose full schedules and wait for my OK.
```

## 16. Decisions and change log

| Date | Decision |
| --- | --- |
| 8 Nov | Fixes from the feasibility check approved; nuScenes dropped; no public checkpoints; third expert only if time allows (BEV or Cylinder3D preferred over PTv3, which has no SemanticKITTI config in Pointcept) |
| 9 Nov | Primary claim = overall mIoU vs stacking; secondary S1-S3 always reported |
| 9 Nov | Gates: Gate 1 Sun 22 Nov, Gate 2 Sun 29 Nov; final_eval once in the week of 30 Nov; submission Sun 13 Dec |
| 9 Nov | Range = 3D distance; absent classes = n/a; experts run no validation or test pass during training; upstream changes only via patch files |
| 9 Nov | Compact data format (1 cm int16 xyz) on a private HF dataset; sequences 11-21 never downloaded |
| 9 Nov | Widen Pointcept's PointClip box; refit class weights with the upstream formulas on expert_train; no TTA; per-point fp16 log-probability outputs |
| 9 Nov | Calibrators fitted on router_dev; calibration compared on final_eval only; per-expert temperatures fitted on router_train |
| 13 Nov | Day-1 check (b): router_train (09, 10) has no bicyclist or motorcyclist points; router_dev (06) has no motorcyclist. Sequences 11-21 have no public labels, so no more labelled data exists. Moving sequences from expert_train was considered and rejected. **Splits kept unchanged** |
| 13 Nov | Because of that: baseline 6b (residual stacking, §8) and secondary result S4 (seen-class mIoU, §6 and §9) added. Class weights `−ln f_c` are undefined for a class with no point in the fitting role; such a class gets weight 0, which has no effect because no target has that class |
| 13 Nov | Pointcept pinned at commit `77f87ab` (upstream main, 2 Nov 2026). Its import chain needs more changes than §5.1 item 6 lists (table in `experts/README.md`); seven plain-Python packages added to `requirements.txt` |
| 13 Nov | Measured from the zip listings (day-1 check a): 2,848,639,094 points in sequences 00-10. Compact data 22.79 GB; expert outputs 18.38 GB per expert; HF total 59.56 GB for two experts, 77.94 GB with a third (§3 estimated 57.8 and 75.5) |
| 13 Nov | **Primary claim changed (§6):** the router must beat the better of baseline 6 and baseline 6b, chosen by mean router_dev mIoU over the three seeds, instead of baseline 6 alone. Reason: baseline 6 cannot predict the two classes router_train lacks, so beating it alone could come from those classes. Decided before any expert or router result exists; the change can only make the claim harder to win |
| 13 Nov | molab notebooks are marimo notebooks: a cell re-runs on its own when a cell it depends on runs, a restarted notebook may run every cell again, and a name can be defined in one cell only. Rule: every script launched from a cell must be safe to repeat, and a script that starts a background job must refuse to start a second copy (`scripts/molab/heartbeat.py` does this). The notebook cells live in `scripts/molab/README.md` and are run through marimo by `tests/test_molab_cells.py` |
| 13 Nov | **Day-1 checks (c), (d), (e) passed on molab** (run of 13 Nov, 00:55-03:05 UTC; raw output in the notebook download under the git-ignored `scripts/molab/result/`). (c) and (d): numbers in §3. (e) 7 of 7 steps: torch 2.11.0+cu130 on sm_120; spconv forward and backward in fp32 and AMP; Pointcept at `77f87ab` with `experts/pointcept.patch` applied imports, and no evaluator hook is registered; the `scatter_min` replacement matches a slow reference; SpUNet rehearsal on synthetic scans: 39.1 M parameters, batch 12, about 118,000 points → 90,600 voxels per scan, median step 0.181 s (GPU part only, no data loading), peak GPU memory 9.8 GiB. The rehearsal is not the timing run. Not set yet on molab: the secrets `HF_TOKEN` and `KITTI_VELODYNE_URL` |
| 13 Nov | **Install finding.** `uv pip install` treated the notebook environment `/tmp/uv-venv` as empty: it added 101 packages and replaced none, among them torch 2.11.0 (a 506 MiB download) with CUDA 13 libraries, although torch 2.11.0+cu130 was already importable. Packages imported after the install are the new copies (numpy 2.4.6 → 2.5.4, pillow 12.3.0 → 13.0.0, huggingface_hub 1.24.0 → 2.4.0), so torch is very probably the new copy too. Every GPU check of (e) ran after the install and passed, and torch still reports 2.11.0+cu130. So "do not reinstall torch" was not kept to the letter: the version and CUDA build are unchanged, the copy is not. Actions: the 101 versions are frozen in `requirements.lock` and used as constraints; `scripts/molab/install.py` now prints where torch is imported from before and after, and fails if its version or CUDA build changes |
| 13 Nov | **Decided by the user: keep the installer's own torch copy.** It is the configuration that passed every check, and `requirements.lock` freezes it. "Do not reinstall torch" now reads: never change torch's version or CUDA build, and install only with `scripts/molab/install.py` (§3 and §15 reworded) |
| 13 Nov | Reported by the user: the tab was closed during the 2 h background run, so check (d) is complete; the molab secrets `HF_TOKEN` and `KITTI_VELODYNE_URL` are set; the three private HF repos exist under the account `b1nswing`. `scripts/hf_store.py check` verifies the repos from molab |
| 13 Nov | Data pipeline written (`protocol/compact.py`, `scripts/pack_data.py`, `scripts/restore_data.py`, `scripts/hf_store.py`). Details fixed while writing it: (1) the 0.5 cm bound of §12 holds for the stored integers; a restored float32 file may exceed it by float32 rounding (at most 0.0015 cm; 0.5001 cm seen on the first 8 frames of sequence 04, laptop run without upload), so restored files are checked against 0.5015 cm; (2) restored `.label` files hold `learning_map_inv[class]` and no instance ids; (3) uploads are refused unless the data repo is private; (4) both scripts skip finished shards, so they are safe to repeat |
| 13 Nov | Metrics written (`eval/metrics.py`, §9) with tests; 15 deliberate breakages of the definitions were each caught by the tests. Choices the plan left open: ECE bin b holds confidences in (b/15, (b+1)/15]; a range bin is [low, high); oracle ties on the true-class probability go to an expert whose argmax is right; bootstrap blocks are consecutive, non-overlapping and never cross a sequence. **Caveat found:** the §9 oracle (the expert with the larger probability on the true class) is not a strict upper bound, because an expert can be right while the other, wrong, expert gives the true class more probability; the "either expert right" bound of §9 has no such case for accuracy. Both are reported, as §9 says; the definitions are unchanged |
| 13 Nov | **Pilot on sequence 04 passed on molab** (raw output: `scripts/molab/result/day_1_checks.ipynb`, git-ignored). Hugging Face check: the token belongs to `b1nswing`; the three repos are private and writable. Pack: 271 frames, 34,069,557 points (equal to day-1 check a), 0.55 GB of scans → 0.27 GB (8.00 bytes per point); largest stored xyz error 0.5000 cm, largest remission error 0.00196; points per class equal to day-1 check (b) for all 20 label values. Restore from Hugging Face, compared with the original files: 0 frames with a different point count, 0 points with a different mapped label, largest xyz error 0.5001 cm (allowed 0.5015 cm), PASSED. Rates in §3; from them, 00-10 would take about 31 min to read and 5 min to upload (an estimate). Test suite on molab: 68 passed, 3 failed, 1 skipped. The 3 failures were in `tests/test_molab_cells.py` and came from the test itself: its fake shell also caught the `fc-list` process that matplotlib starts when marimo runs a notebook. The fake now takes only the notebook's own commands; no pipeline code was involved |
| 13 Nov | Changes before the full run, after the pilot: (1) a shard and its `.json` go up in one commit, so the `.json` that marks a shard as done cannot exist without the shard, and 00-10 needs 54 more commits instead of 107 (Hugging Face rate-limits commits; the exact limit was not looked up); (2) the label zip download has a 60 s stall timeout and continues after a broken connection; (3) `manifest.json` and the pack output list the points per class of each sequence. The upload change is tested against a fake repo only; its first real use is the full run |
| 13 Nov | **Sequences 00-10 are packed and in `b1nswing/semantickitti-compact`** (molab run approved by the user; raw output: `scripts/molab/result/data.ipynb`, git-ignored). 54 shards, 23,201 frames, 2,848,639,094 points, 22.79 GB (22.52 GB in this run plus the pilot's 0.27 GB), 8.00 bytes per point; largest stored xyz error 0.5000 cm, largest remission error 0.00196. For each of the 11 sequences the frame count, the point count and the points per class equal day-1 checks (a) and (b). Packing the 53 new shards took 2,094 s (rates in §3), one commit per shard. Restore of all four roles from Hugging Face: every shard matched its sha256, 56.29 GB written in 109 s, every file present with the manifest's point count, and the split check on disk passed for every role (15,237 / 2,792 / 1,101 / 4,071). `tests/test_splits.py` with `SEMANTICKITTI_ROOT` set: 22 passed, none skipped. Full suite on molab: 77 passed, 1 skipped. Limit of the check: only sequence 04 was compared point by point with original files; the other sequences were checked while packing (rounding error of every frame, shard read back identical) and by the counts above |
| 13 Nov | Task 5 is done in two steps: the voxel expert (SpUNet) first, the CENet patch second, so that SpUNet's first epoch can be timed on molab while the CENet patch is written. A second local environment on the laptop (Python 3.13, torch 2.11.0 with CUDA 12.6, spconv 2.3.8, RTX 2050 with 4 GB; git-ignored `.venv313`) runs the real Pointcept code on synthetic scans. Numbers from it are code checks only and are never reported as results |
| 13 Nov | **Voxel expert, decisions made while writing it (§5.1).** (1) Clip box ±1000 m on every axis: no point is clamped. First look on the 8 real frames of sequence 04 held on the laptop: labelled points reach 50.0 m and all points 80.6 m; upstream's box would move 4.1% of the labelled points; the numbers for every role come from `scripts/data_extent.py` on molab. (2) Class weights `−ln(f_c)` on expert_train differ from upstream's list by at most 0.54 (truck). (3) Outputs: one forward pass through upstream's validation path, with a fixed random seed per frame; every point takes the output of its voxel, so points that share a 5 cm voxel have the same row. Upstream's test path also averages over several voxelisations; that is left out together with the 4 rotations, as test-time augmentation. (4) Inference in full precision, as upstream's evaluation code does; spconv 2.3.8 failed in half precision with the model in evaluation mode (laptop). (5) Checkpoints: upstream's file (model, optimizer, schedule, epoch) uploaded after every epoch; a session continues only a checkpoint with the same recipe fingerprint; the learning rates across a stop and restart equalled an uninterrupted schedule (laptop test); a continued session uses seed + epochs done, so an interrupted run is not bit-identical to an uninterrupted one. (6) After each upload the checkpoint repo's history is squashed (irreversible, that repo only) so old checkpoints do not use the quota; the effect on the quota is not verified. (7) Stored float16 rows sum to 1 within 0.001 (0.0009 for a uniform row); rounding can swap the two most likely classes when their log-probabilities differ by less than about 0.002 |
| 13 Nov | Laptop checks of the wider clip box on synthetic full-size scans (not molab numbers): at batch 1 the training step took 0.318 s against 0.258 s with upstream's box, with 10% more voxels; with batch 12 the sparse grid was about 7 times larger than spconv's 32-bit cell count and training steps still ran with finite loss. The cost on real data is measured by the timing run |
| 14 Nov | **Voxel expert on molab, real data** (raw output: `scripts/molab/result/SpUNet_check.ipynb`, git-ignored). Restore of expert_train and router_dev: 16,338 frames, 40.01 GB in 84 s, split checks passed. **Clip-box check passed:** our box moves 0 points in every role. Upstream's box would have moved 33,542,720 labelled points of expert_train (1.8%), 5,907,036 of router_train (1.8%), 3,906,648 of router_dev (3.1%) and 10,293,227 of final_eval (2.2%). Largest coordinate in any role: 81.15 m; lowest z: −32.49 m. Labelled points per range bin (0-10, 10-20, 20-30, 30-40, 40+ m): expert_train 62.9 / 26.2 / 6.9 / 2.6 / 1.4%; router_train 63.6 / 26.2 / 6.5 / 2.5 / 1.2%; router_dev 52.6 / 26.3 / 12.2 / 5.9 / 3.0%; final_eval 61.7 / 26.5 / 7.1 / 3.0 / 1.7%. **First epoch of run `spunet-v1`** (the 50-epoch recipe): 1,269 steps in 6.1 min, 0.1 min waiting for data, peak GPU memory 12.2 GiB, loss 1.41 at step 100 and 0.43 at step 1,200, checkpoint uploaded in 5 s, history squash accepted. **Alignment test passed** on 10 router_dev frames from that checkpoint: one float16 row per point (1,224,003 points), all finite, largest row-sum error 5.47e-4, most likely class equal to the label for 77.9% of 1,134,126 labelled points (chance 5.3%). Writing the 10 frames took 1.08 s per frame, start-up included |
| 14 Nov | **The test suite did not run in that molab session:** pytest stopped while collecting, because molab's Python has an installed package named `tests`, which hid the helper imported as `tests.synthetic`. The helper is now `tests/synthetic_scans.py`, imported by its own name. The other steps of the run do not depend on the suite. It must pass in the next molab run |
| 14 Nov | **Finding: label reach differs between roles.** The farthest labelled point is at 81.34 m in expert_train and 80.44 m in final_eval, but at 50.00 m in router_train and 50.01 m in router_dev (all points reach about 80 m in every role). Recorded as known limitation 9 in §4; `scripts/data_extent.py` now also counts labelled points beyond 50 m. The splits and the metrics are unchanged |
| 14 Nov | **Proposed SpUNet schedule: the upstream recipe unchanged**, 50 epochs, continuing run `spunet-v1` from its epoch-1 checkpoint. Projection from epoch 1: 5.2 h in total, well inside one 12 h session and far below the 24 h limit of §5.1. Run as a background job with `scripts/molab/job.py` (never two jobs of one name; the log is in the persistent folder). Waiting for the user's OK |
| 15 Nov | **Range expert (CENet) written** (§5.2), pinned at upstream commit `9a84103` (MIT). The patch touches four files: `np.float` → `np.float32`; `cv2`, `matplotlib`, `tensorboard` optional; no validation set and no validation pass when the validation list is empty (ours is); stages 2 and 3 start from the last checkpoint of the stage before, not from `SENet_valid_best`; a session can continue its own checkpoint; a call after every epoch. No new package is needed. Kept as upstream: model, losses, optimizer, batch 6, augmentation, mixed precision in training, seed 1024. Upstream's stage 1 turned out to run two cosine cycles of 50 epochs, not one of 100 |
| 15 Nov | **CENet outputs, decisions (§5.2 items 4-6).** (1) Soft KNN: the same pixels as upstream's KNN vote (7 × 7 window, the point's own range in the centre, the 7 closest in range after Gaussian weighting, cut-off 2.0), with the pixels' distributions averaged instead of their most likely classes counted. Tested: with one-hot pixel outputs it equals upstream's vote for every point of a random scene, and it equals a point-by-point reference. (2) As in upstream, the point's own pixel always counts as a neighbour, even when a closer point occupies it. (3) The network's "unlabeled" output is dropped and the 19 classes renormalised; a point with no usable class mass gets a uniform row. (4) `lost_pixel` = the range stored in the point's pixel is smaller than the point's own range. (5) Outputs use the image width of the stage of the checkpoint (2048 for the finished model), full precision, one forward pass; upstream infers in mixed precision. (6) A continued session uses seed 1024 + epochs done. (7) `scripts/train_cenet.py --time-stages N` times N steps at each of the three widths from untrained weights and keeps nothing; it exists because one epoch of stage 1 says nothing about stages 2 and 3 |
| 15 Nov | CENet on the laptop GPU with synthetic scans (code checks, not results): two epochs of stage 1 with a stop in between, then stages 2 and 3; the learning rate after the restart was the end of the warm-up (1e-2), not its start; no `SENet_valid_best` file was written; outputs of 3 frames passed the form checks; the model built for the outputs gave the same result as the trainer's model. Upstream's data loader cannot start worker processes on Windows, so local runs use none; molab is not affected |
| 15 Nov | **SpUNet is trained** (raw output: `scripts/molab/result/05_spunet_full_run.ipynb`, git-ignored). The user started the proposed schedule on 14 Nov, 20:43 UTC, which is the approval. Run `spunet-v1` continued from its epoch-1 checkpoint in the repo and trained epochs 2 to 50 in one background job of 255.0 min, ending 15 Nov, 00:58 UTC, with exit code 0: 5.1 min per epoch (5.9 for the first), 1,269 steps each, 0.1 min waiting for data, peak GPU memory 12.0 to 12.7 GiB, every checkpoint uploaded in 4 to 9 s. Training loss printed at step 1,200 of epoch 2: 0.386; of epoch 50: 0.086. The model is the last checkpoint, as planned; it has not been evaluated on any split. Before the job the test suite passed on molab (108 passed, 1 skipped, at commit `40d138f`) |
| 15 Nov | Label reach, quantified by `scripts/data_extent.py` on molab: labelled points beyond 50 m number 1,634,667 in expert_train (0.09% of its labelled points), 0 in router_train, 0 in router_dev and 197,829 in final_eval (0.04%). §4 item 9 updated |
| 15 Nov | **CENet check on molab, real data** (raw output: `scripts/molab/result/06_cenet_check.ipynb`, git-ignored). Test suite at commit `5ae39ad`: 120 passed, 1 skipped; this was the first run of the CENet code on Linux, with loader processes. **Finished SpUNet model** (epoch 50), alignment test on 10 router_dev frames: passed, most likely class equal to the label for 88.1% of 1,134,126 labelled points (the epoch-1 model had 77.9%), largest row-sum error 4.55e-4. **CENet timing and first epoch:** numbers in §3; training loss of epoch 1 (upstream's sum over the main and three auxiliary heads): 13.39. **CENet alignment test** on the same 10 frames from the epoch-1 checkpoint, at 64 × 512: passed, 70.9% of the labelled points, largest row-sum error 5.41e-4. At that width 78.2% of the points share their pixel with a closer point (`lost_pixel`); the finished model works at 64 × 2048, where this share will be lower |
| 15 Nov | **Proposed CENet schedule: the upstream recipe unchanged**, 100 + 30 + 30 epochs, continuing run `cenet-v1` from its epoch-1 checkpoint. Projected 22.9 h in total, so two or three molab sessions of at most 12 h; the launcher continues from the last uploaded checkpoint in each. Run as a background job with `scripts/molab/job.py`. Waiting for the user's OK |
| 15 Nov | `scripts/eval_expert.py` written: baseline 1 of §8 (a single expert), scored from its stored outputs with the §9 code. Choices: the expert's distribution for a point is softmax of the stored log-probabilities, which is exp(logp) without the float16 rounding of the row sum; the script accepts router_train and router_dev only, so final_eval cannot be scored by accident (§4 rule 6); it also saves the confusion matrix of every frame for the later bootstrap. Scoring the frozen SpUNet on router_dev selects nothing: the expert was fixed before any score existed |
| 15 Nov | **CENet full run started by the user** with the schedule proposed above (that is the approval). The session it was started in ended; in the next session the job started at 08:38 UTC and continued from the checkpoint repo, which held 7 finished epochs. Seen in the output the user pasted at 08:46 UTC: `epoch 8/160 done (stage 1, epoch 8/100): 5.0 min, waited for data 0.4 min, peak GPU memory 6.7 GiB, train loss 7.554, checkpoint uploaded in 3 s` (epoch 1 had 13.39), and upstream's own counter at its epoch index 8, 0.117 s per step. So the continuation across sessions works on molab. **The job log of the first session was gone** from `/marimo/storage/jobs` (§3). Consequence: the record of a run is its `state.json`, not the log. New `scripts/run_history.py` prints every finished epoch from that file, marks pauses between epochs, and compares the local copy with the checkpoint repo's; a disagreement would mean a second copy of the run is uploading to the same place (the job runner can only refuse a second copy on the same machine). molab cell 5 now uses it |
| 15 Nov | **First result: SpUNet (voxel expert, epoch 50) on router_dev, all 1,101 scans** (raw output: `scripts/molab/result/08_spunet_dev_scores.ipynb`, git-ignored; §8 baseline 1, §9 metrics; one forward pass per scan, no test-time augmentation). 124,257,553 scored points. **mIoU 61.2%** (mean over the 18 classes that occur in sequence 06; motorcyclist has no point there and is n/a); 60.4% over the 17 router-side classes (S4); point accuracy 88.4%. IoU per class (%): car 85.2, bicycle 46.3, motorcycle 38.0, truck 62.6, other-vehicle 47.9, person 45.2, bicyclist 73.8, motorcyclist n/a, road 90.3, parking 45.8, sidewalk 69.0, other-ground 5.3, building 90.2, fence 49.8, vegetation 78.0, trunk 64.4, terrain 86.3, pole 71.2, traffic-sign 51.7. mIoU per range bin: 66.6% at 0-10 m (65,376,529 points), 59.2% at 10-20 m (32,648,827), 53.5% at 20-30 m (15,216,639), 43.8% at 30-40 m (7,294,427), 38.2% at 40 m and more (3,721,131); far subset (30 m and more) 42.1% (11,015,558 points). Calibration without any temperature: ECE 7.33%, NLL 0.668, Brier 0.193. Alignment test on the same outputs: passed (88.1% on the 10 sample frames, row-sum error 4.55e-4). Not looked into yet: which classes are confused with which (the printed summary has no confusion table; the result file stayed on molab) |
| 15 Nov | **CENet run, first two sessions** (same notebook, cells 4 and 5). History read from `state.json` by `scripts/run_history.py`: epoch 1 on 15 Nov 04:42 UTC (the check); epochs 2 to 7 in the session the user started the run in, 08:08 to 08:34 UTC; that session ended; epochs 8 to 11 in the next one by 08:58 UTC, after a pause of 5 min. 4.9 to 5.0 min per epoch, uploads 2 to 33 s, train loss 13.39 → 7.19. At 09:03 UTC the checkpoint repo held the same 11 epochs as the session's disk, so no second copy of the run was uploading. The record of epoch 7 has no upload time: the state file is uploaded before that time is written into it, so the last record a new session reads from the repo never has one (expected, harmless). The first epoch of each process shows a peak of 6.7 GiB, the later ones 3.4 GiB |
| 15 Nov | **Storing expert outputs (§5.3): code written**, tested on the laptop with made-up outputs and a folder standing in for the repo (not yet run on molab). Choices: (1) shards of up to 100 frames per sequence, 41 per expert, one commit per shard with its description, manifest last; an interrupted upload is finished by the next call. (2) **Not compressed:** the low bits of float16 log-probabilities are close to noise, and the 100 GB budget holds the plain size (60.0 GB with the data, §3). (3) One expert folder in the repo holds the outputs of one checkpoint; a second checkpoint is refused, and outputs of untrained weights are refused. (4) Only router_train and router_dev can be packed or restored; final_eval and expert_train are refused by the code. (5) Every frame is checked again when packed (one row per point of its scan, float16, finite, rows are distributions) and every shard is read back and compared. (6) Restoring writes the stored float16 values unchanged (`dumps.write_stored`); `restore_dumps.py --compare-with` compares the repo's copy with the packing machine's files bit for bit. (7) `scripts/eval_expert.py` now also prints recall, precision and the main confusion per class and saves the confusion matrix; these are for error analysis and are not §9 metrics. **Proposed next molab step (cell 6): SpUNet outputs for router_train and router_dev, 18.4 GB uploaded, about 25 min; waits for the user's OK** |
| 15 Nov | **SpUNet outputs stored and verified on molab** (the user ran the proposed cell, which is the OK; raw output: `scripts/molab/result/09_spunet_outputs_stored.ipynb`, git-ignored). Outputs for all 3,893 scans of router_train and router_dev (483,766,411 points) from checkpoint `94624fcee086` (epoch 50); router_dev's files are the ones scored earlier that day. Alignment test on 20 frames: passed, 87.3% of 2,363,985 labelled points, row-sum error 4.65e-4. Packed into 41 shards, 18.38 GB; largest row-sum error over all frames 5.86e-4; every shard read back identical. Then all 41 shards downloaded again: **3,893 frames compared with the files on the disk, 0 differ.** Timings in §3. **Scores from the stored outputs, router_dev:** identical to the first measurement (61.2% mIoU, 60.4% over 17 classes, 88.4% accuracy, ECE 7.33%). New, recall / precision per class and the main confusion: car 88.6 / 95.7 with 6.8% of its points taken for other-vehicle; truck 73.3 / 81.2 with 20.8% taken for other-vehicle; other-vehicle 70.2 / 60.1; motorcycle 42.0 / 80.1 with 29.0% taken for motorcyclist, a class without any point in router_dev; other-ground 5.8 / 37.8 with 45.0% taken for terrain; traffic-sign 55.3 / 88.8 with 16.7% taken for pole; bicycle 60.2 / 66.8 with 20.6% taken for vegetation. **router_train (sequences 09, 10; 2,792 scans, 337,315,584 scored points):** mIoU 60.1% (17 classes occur; bicyclist and motorcyclist n/a), accuracy 85.7%. IoU per class (%): car 93.8, bicycle 14.4, motorcycle 74.9, truck 68.2, other-vehicle 30.9, person 65.7, road 78.9, parking 61.3, sidewalk 70.6, other-ground 0.4, building 86.8, fence 69.8, vegetation 80.6, trunk 58.2, terrain 45.8, pole 67.9, traffic-sign 53.6. Largest confusions: 38.1% of terrain taken for vegetation, 17.6% of road taken for sidewalk. mIoU per range bin: 64.7, 57.6, 51.5, 48.9, 42.4%; far subset 46.9%. Calibration: ECE 9.68%, NLL 0.776, Brier 0.244 |
| 16 Nov | **CENet trained: 160 of 160 epochs** (raw output: `scripts/molab/result/07_cenet_full_run.ipynb`, git-ignored; history printed by `scripts/run_history.py` from the run's `state.json`). Four processes in three sessions: epoch 1 (the check, 15 Nov 04:42 UTC); epochs 2 to 7 (08:08 to 08:34); epochs 8 to 128 (08:43 to 20:35, ended by the 12 h session limit); epochs 129 to 160 (20:53 on 15 Nov to 07:43 on 16 Nov). Pauses of 5 and 9 min at the two session changes. Time per stage in §3; 23.5 h of training in all. Training loss (upstream's sum over the main and three auxiliary heads): 13.39 in epoch 1, 5.67 in epoch 50, 6.48 in epoch 51 (stage 1 restarts its learning rate there, as upstream does), 5.35 in epoch 100; stage 2 from 6.75 to 5.32; stage 3 from 6.72 to 5.45. In a fourth session (16 Nov 11:08 UTC) the job found 160 of 160 epochs in the checkpoint repo and did nothing (exit code 0). **Not known yet: how good the model is.** No validation ran during training (§5.2), and the alignment test has only run on the epoch-1 model |
| 16 Nov | **Stored outputs are reused, not recomputed.** The cell that stored SpUNet's outputs ran again by itself when the notebook restarted in a new session (the user interrupted it). It would have computed the outputs a second time and compared them with the stored ones; a repeated GPU computation can differ in the last bits. New option `--reuse-stored` of `scripts/dump_spunet.py` and `dump_cenet.py`: if the outputs repo holds this checkpoint's outputs for the requested roles, they are restored and nothing is computed. `scripts/pack_dumps.py` now repeats the alignment test on 10 frames per role before it uploads, and uploads nothing if it fails: the notebook runs its commands one after another whether or not the one before failed. molab cells 5 and 6 are empty now (no job is running). **Proposed next molab step (cell 4): CENet's outputs for router_train and router_dev written at 64 × 2048, stored (18.9 GB upload), compared and scored; waits for the user's OK** |
| 16 Nov | **CENet (range expert, epoch 160) scored; outputs stored and verified** (the user ran the proposed cell, which is the OK; raw output: `scripts/molab/result/10_cenet_outputs_stored.ipynb`, git-ignored). Outputs at 64 × 2048 for all 3,893 scans of router_train and router_dev from checkpoint `f122b3d2955f`; **25.8% of the points share their pixel with a closer point** (`lost_pixel`; 78.2% at width 512 on 15 Nov). Alignment test on 20 frames: passed, 86.1% of 2,363,985 labelled points, row-sum error 5.01e-4. Stored: 41 shards, 18.87 GB, every shard read back identical; then downloaded again: **3,893 frames compared, 0 differ.** **router_dev (1,101 scans, 124,257,553 scored points): mIoU 54.6%** (18 classes occur), 53.3% over the 17 router-side classes, accuracy 86.9%. IoU per class (%): car 76.7, bicycle 22.8, motorcycle 45.9, truck 46.2, other-vehicle 36.0, person 32.1, bicyclist 77.2, motorcyclist n/a, road 87.9, parking 62.1, sidewalk 68.9, other-ground 3.3, building 88.3, fence 36.4, vegetation 74.2, trunk 43.6, terrain 85.6, pole 52.3, traffic-sign 43.3. mIoU per range bin: 60.2, 54.0, 41.7, 35.3, 30.8%; far subset 33.8%. Calibration: ECE 7.94%, NLL 0.715, Brier 0.215. Largest confusions: other-ground 47.1% taken for terrain; bicycle 33.8% for vegetation; other-vehicle 27.6% for car; truck 25.9% for other-vehicle; fence 23.9% for vegetation; trunk 22.0% for pole. **router_train (2,792 scans, 337,315,584 scored points): mIoU 55.6%** (17 classes occur), accuracy 86.2%. IoU per class (%): car 86.5, bicycle 11.6, motorcycle 65.6, truck 19.4, other-vehicle 25.7, person 71.0, road 84.6, parking 67.3, sidewalk 74.5, other-ground 0.3, building 82.6, fence 64.0, vegetation 80.4, trunk 55.3, terrain 51.8, pole 64.0, traffic-sign 41.5. mIoU per range bin: 59.6, 55.1, 45.4, 41.1, 37.4%; far subset 40.0%. Calibration: ECE 8.26%, NLL 0.634, Brier 0.228 |
| 16 Nov | **The two experts side by side** (numbers from the two rows above and the 15 Nov rows; nothing new was computed). router_dev mIoU: SpUNet 61.2%, CENet 54.6%, so SpUNet is the best single expert by 6.6 points. SpUNet is ahead in every range bin on router_dev (by 6.4, 5.2, 11.8, 8.5 and 7.4 points from near to far). CENet has the higher IoU on router_dev for parking (62.1 vs 45.8), motorcycle (45.9 vs 38.0) and bicyclist (77.2 vs 73.8); on router_train for road, parking, sidewalk, terrain and person, and it has the lower NLL there (0.634 vs 0.776). Whether that is enough for fusion to gain is what Gate 1 measures: the oracle and the two averages are next |
| 16 Nov | **Fusion without training: code written** (`router/fusion.py`, `scripts/eval_fusion.py`; tested on the laptop with made-up outputs, not yet run on molab). It scores each expert, baseline 2 (mean of probabilities), baseline 3 (softmax of the mean log-probability, i.e. the renormalised geometric mean), the §9 oracle and "either expert right" with `eval/metrics.py`, and prints the two Gate 1 numbers that need no training. Choices: (1) **the experts' outputs are used as stored, T_k = 1.** §8 does not say whether baselines 2 and 3 use the temperatures of §7; they are not fitted yet. Once T_k exists both versions will be reported. (2) The script also counts, per range bin, where both experts, one or neither is right; this is a description, not a §9 metric. (3) Like `eval_expert.py` it accepts router_train and router_dev only. Next molab step (cell 4): router_dev, about 10 min, nothing trained or uploaded |
| 17 Nov | **Fusion without training on router_dev, all 1,101 scans** (raw output: `scripts/molab/result/11_fusion_without_training.ipynb`, git-ignored; both experts' outputs restored from the outputs repo; T_k = 1; 124,257,553 scored points; 0.38 s per scan). The two single-expert rows repeat the earlier measurements exactly. mIoU / mIoU over 17 classes / accuracy / mIoU at 30 m and more / ECE / NLL / Brier: **SpUNet** 61.2 / 60.4 / 88.4 / 42.1 / 7.33% / 0.668 / 0.193; **CENet** 54.6 / 53.3 / 86.9 / 33.8 / 7.94% / 0.715 / 0.215; **mean of probabilities (baseline 2)** 63.6 / 62.4 / 89.0 / 41.5 / 3.61% / 0.504 / 0.172; **mean of log-probabilities (baseline 3)** 62.5 / 61.1 / 89.0 / 40.4 / 6.78% / 0.574 / 0.180; **oracle** 71.6 / 70.8 / 91.6 / 50.4; **either expert right** 71.6 / 70.8 / 91.6 / 50.5. mIoU per range bin (0-10, 10-20, 20-30, 30-40, 40+ m): SpUNet 66.6, 59.2, 53.5, 43.8, 38.2; CENet 60.2, 54.0, 41.7, 35.3, 30.8; mean of probabilities 70.3, 61.3, 52.6, 43.0, 38.0; mean of log-probabilities 70.0, 59.9, 49.8, 42.0, 37.0; oracle 77.4, 69.4, 62.5, 52.0, 46.6. **So plain averaging gains below 20 m (+3.7 and +2.1 over SpUNet) and loses a little from 20 m on (−0.9, −0.8, −0.2).** IoU per class, SpUNet / CENet / mean of probabilities / oracle: car 85.2 / 76.7 / 82.7 / 90.9; bicycle 46.3 / 22.8 / 43.3 / 58.1; motorcycle 38.0 / 45.9 / 51.5 / 63.0; truck 62.6 / 46.2 / 62.3 / 74.6; other-vehicle 47.9 / 36.0 / 46.3 / 66.0; person 45.2 / 32.1 / 52.7 / 59.4; bicyclist 73.8 / 77.2 / 84.7 / 84.4; road 90.3 / 87.9 / 90.3 / 93.0; parking 45.8 / 62.1 / 63.1 / 74.3; sidewalk 69.0 / 68.9 / 72.5 / 78.1; other-ground 5.3 / 3.3 / 2.9 / 8.7; building 90.2 / 88.3 / 91.5 / 93.6; fence 49.8 / 36.4 / 50.9 / 60.0; vegetation 78.0 / 74.2 / 78.2 / 82.0; trunk 64.4 / 43.6 / 65.2 / 74.8; terrain 86.3 / 85.6 / 86.3 / 89.2; pole 71.2 / 52.3 / 70.5 / 78.5; traffic-sign 51.7 / 43.3 / 50.8 / 59.8 (the full table with baseline 3 is in the notebook). Where the experts are right, share of all labelled points: both 83.7%, only SpUNet 4.7%, only CENet 3.2%, neither 8.4%; their most likely classes differ on 10.4% of the points (8.3% at 0-10 m, 17.6% at 40 m and more). **Gate 1, the parts that need no training: oracle − best single = +10.4 mIoU points; mean of probabilities − best single = +2.5 (24% of the way to the oracle); mean of log-probabilities +1.3 (13%).** Note for the report: the oracle is not a strict upper bound per class (bicyclist: 84.4 against 87.1 for baseline 3), as stated in §9 |
| 17 Nov | **Temperatures T_k (§7): code written** (`router/temperature.py`, `scripts/fit_temperatures.py`; tested on the laptop, not yet run on molab). Choices: (1) the fit uses every labelled point of router_train with equal weight (the plain NLL of §9, not class-weighted); (2) LBFGS runs on ln T, so T stays positive, from T = 1, in float64; the NLL code is checked against `eval/metrics.py`; (3) the result names the checkpoint of each expert, and `scripts/eval_fusion.py --temperatures` refuses temperatures fitted for another checkpoint; (4) it is uploaded to the checkpoint repo as `router/temperatures.json`; a fit on a sample is marked and never uploaded. **Baselines 2 and 3 will be reported both ways**, with the outputs as stored (T = 1, measured 17 Nov) and with T_k: §8 does not say which, and neither version is dropped. Next molab step (cell 4): the fit on router_train, then `eval_fusion.py` on router_dev with the fitted T_k; about 25 min |
| 17 Nov | **Temperatures fitted on router_train; fusion on router_dev with them** (raw output: `scripts/molab/result/12_temperatures.ipynb`, git-ignored). Fit on all 2,792 scans, 337,315,584 labelled points per expert: **SpUNet T = 2.2083, NLL 0.7755 → 0.5054; CENet T = 1.9372, NLL 0.6339 → 0.4610.** The NLL at T = 1 repeats the router_train scores of 15 and 16 Nov exactly. Stored in the checkpoint repo as `router/temperatures.json`. **router_dev with T_k (1,101 scans, 124,257,553 scored points)**, mIoU / mIoU over 17 classes / accuracy / mIoU at 30 m and more / ECE / NLL / Brier: SpUNet 61.2 / 60.4 / 88.4 / 42.1 / 1.91% / 0.454 / 0.182; CENet 54.6 / 53.3 / 86.9 / 33.8 / 1.00% / 0.492 / 0.199; mean of probabilities 63.3 / 62.0 / 89.0 / 40.6 / 3.36% / 0.407 / 0.170; mean of log-probabilities 62.2 / 60.7 / 89.0 / 40.1 / 0.82% / 0.405 / 0.168; oracle 71.4 / 70.7 / 91.5 / 49.8; either expert right 71.7 / 70.9 / 91.6 / 50.6. mIoU per range bin (0-10, 10-20, 20-30, 30-40, 40+ m): mean of probabilities 70.4, 60.9, 51.1, 42.3, 37.0; mean of log-probabilities 69.7, 59.6, 49.1, 41.7, 36.6; oracle 77.2, 69.3, 62.3, 51.6, 45.8. **What the temperatures change, against T = 1 (first 17 Nov row):** each expert's mIoU and accuracy are identical, as they must be; each expert's calibration on router_dev improves a lot although T was fitted on router_train (SpUNet ECE 7.33% → 1.91%, NLL 0.668 → 0.454; CENet ECE 7.94% → 1.00%, NLL 0.715 → 0.492); both averages lose 0.3 mIoU points (63.6 → 63.3 and 62.5 → 62.2) and gain in NLL (0.504 → 0.407 and 0.574 → 0.405); the oracle moves from 71.6 to 71.4. Gate 1 numbers with T_k: oracle − best single +10.2, mean of probabilities − best single +2.1, mean of log-probabilities +1.0. Both versions of baselines 2 and 3 stay in the report (decision of 17 Nov) |
| 17 Nov | **Router inputs (§7): code written** (`router/features.py`, `router/data.py`, `router/files.py`, `scripts/fit_feature_stats.py`; tested on the laptop against a point-by-point reference, not yet run on molab). The 13 inputs, in order: per expert max probability, entropy, margin (6); disagreement and Jensen-Shannon divergence (2); range, elevation angle, intensity, density (4); `lost_pixel` (1). Choices where §7 leaves room: (1) all quantities of the experts are taken on `softmax(logp / T_k)`, computed in float32 from the stored float16 outputs; (2) logarithms are natural, so entropy lies in [0, ln 19] and the divergence in [0, ln 2]; the divergence is computed as the entropy of the average distribution minus the average entropy; (3) **density counts the point itself:** ln(1 + n), n = points of the same scan with the same `floor(xyz / 0.5 m)`, so the smallest value is ln 2; (4) intensity is the remission value of the restored scan (0 to 1 in steps of 1/255, §12); (5) **the mean and standard deviation are taken over all points of router_train, labelled or not** (no label is read; the standard deviation divides by N); an input that never varies would be set to 0; (6) the two 0/1 inputs are standardised like the others, as §7 says "each"; (7) the statistics file names the expert checkpoints and the temperatures, and is refused for any other. Next molab step (cell 4): the statistics on router_train, about 10 min, nothing trained |
| 17 Nov | **Router inputs measured on router_train** (raw output: `scripts/molab/result/13_router_inputs.ipynb`, git-ignored). The tests of the new router code ran on molab for the first time: 32 passed. Statistics over all 349,113,723 points of the 2,792 scans, at T = 2.2083 and 1.9372; stored in the checkpoint repo as `router/feature_stats.json`. Mean / standard deviation / smallest / largest: SpUNet max probability 0.850 / 0.178 / 0.090 / 1.000; SpUNet entropy 0.531 / 0.491 / 0.000 / 2.873; SpUNet margin 0.768 / 0.278 / 0.000 / 1.000; CENet max probability 0.860 / 0.165 / 0.104 / 1.000; CENet entropy 0.475 / 0.401 / 0.000 / 2.777; CENet margin 0.772 / 0.275 / 0.000 / 1.000; disagreement 0.125 / 0.331 / 0 / 1; Jensen-Shannon divergence 0.054 / 0.099 / 0.000 / 0.691; range 11.16 / 9.67 / 1.24 / 80.79 m; elevation −0.146 / 0.130 / −0.472 / 0.178 rad; intensity 0.288 / 0.141 / 0.000 / 0.988; density 3.867 / 1.391 / 0.693 / 7.986; `lost_pixel` 0.261 / 0.439 / 0 / 1. **Checks against what was known:** `lost_pixel` is set for 26.1% of the points (25.8% over both roles on 16 Nov); the experts' most likely classes differ on 12.5% of all points (10.4% of the labelled points of router_dev); the mean max probability at T_k, 0.850 and 0.860, sits next to the experts' accuracy on router_train, 85.7% and 86.2%, as it should after temperature scaling; entropy stays below ln 19 = 2.944 and the divergence below ln 2 = 0.693; the smallest density is ln 2 (a point alone in its voxel) and the largest corresponds to about 2,900 points in one 0.5 m voxel; the largest elevation, 0.178 rad (10.2°), is above the sensor's nominal +3° (single points; not looked into) |
| 17 Nov | **Stacking baselines 6 and 6b: code written** (`router/losses.py`, `models.py`, `training.py`, `scripts/train_stacking.py`; tested on the laptop with made-up scans, not yet run on molab). Choices where §7 and §8 leave room: (1) **inputs:** the 38 log-probabilities are taken at the temperatures, `ln softmax(logp_k / T_k)`, and each of them, like each of the 13 router inputs, is standardised with its mean and standard deviation over all points of router_train (agreed with the user before coding; raw log-probabilities reach large negative values). `scripts/fit_feature_stats.py` now records these 38 pairs too, so the file of 17 Nov is computed once more. (2) **6b** adds the network to `mean_k ln softmax(logp_k / T_k)`, so it starts as baseline 3 at the temperatures. (3) **L_seg per scan, labelled points only:** the cross-entropy is the weighted mean `Σ w(y_i)·(−ln p_i(y_i)) / Σ w(y_i)` with w = −ln f_c of router_train (0 for bicyclist and motorcyclist, which have no point there); Lovász-Softmax is the mean over the classes present in the scan, written from the paper and checked against its set definition; the loss of a step is the mean over its 4 scans. (4) **Optimisation:** AdamW with weight decay on every parameter; the cosine schedule runs per step from 0.001 to 0 over all 13,960 steps without warm-up; the scan order is drawn anew for every epoch from the seed, which also sets the initial weights; the model of the last step is kept. (5) router_dev is scored once, after training; nothing is selected on it. (6) A run is stored in the checkpoint repo under `router/runs/<method>-seed<seed>/` with its recipe, the report and the confusion matrix of every dev scan (for the bootstrap of §9); a repeated call reports the stored run, and the same name with another recipe is refused. (7) After 30 steps a run projects its total time and stops if that exceeds 45 min, so no run longer than about an hour starts unasked. (8) `scripts/fit_temperatures.py` and `fit_feature_stats.py` now reuse the file in the checkpoint repo when it fits the checkpoints in use: the two temperatures and the statistics must not change once models depend on them. **Proposed next molab step (cell 4): baselines 6 and 6b with seed 0; about 1 hour in all (not measured); waits for the user's OK** |
| 17 Nov | **Stacking baselines 6 and 6b, seed 0** (the user ran the proposed cell, which is the OK; raw output: `scripts/molab/result/14_stacking_seed0.ipynb`, git-ignored). The new training tests passed on molab (39). The input statistics were computed again with the 38 log-probabilities (their means lie between −9.9 and −3.7, the smallest value is −57.7) and replaced the file in the checkpoint repo; the 13 inputs came out as on 17 Nov. Each model: 25,619 parameters, 20 epochs, 13,960 steps, 9.6 min; runs stored under `router/runs/stacking-seed0/` and `router/runs/stacking_residual-seed0/`. Training loss (mean L_seg per scan), first → last epoch: 0.903 → 0.585 for 6, 0.753 → 0.579 for 6b. **router_dev (1,101 scans, 124,257,553 scored points), 6 / 6b: mIoU 54.9% / 54.9%; mIoU over the 17 router-side classes 58.1% / 58.1%; accuracy 87.5% / 87.6%; mIoU at 30 m and more 39.9% / 39.7%; ECE 4.36% / 4.37%; NLL 0.499 / 0.487; Brier 0.191 / 0.189.** IoU per class (%), 6 / 6b: car 85.1 / 85.3; bicycle 32.7 / 34.5; motorcycle 42.2 / 35.8; truck 56.8 / 58.4; other-vehicle 30.6 / 30.6; person 22.4 / 27.9; **bicyclist 0.0 / 0.0**; motorcyclist n/a; road 89.1 / 89.1; parking 63.7 / 64.8; sidewalk 71.2 / 71.1; other-ground 1.3 / 1.1; building 91.3 / 91.0; fence 48.0 / 46.2; vegetation 79.3 / 79.0; trunk 61.4 / 60.8; terrain 83.2 / 83.7; pole 72.4 / 72.9; traffic-sign 57.3 / 56.6. mIoU per range bin (0-10, 10-20, 20-30, 30-40, 40+ m): 6: 59.2, 53.5, 49.8, 41.5, 36.6; 6b: 59.6, 53.7, 48.9, 41.2, 36.5 |
| 17 Nov | **What the stacking result shows** (comparison of the row above with the 15-17 Nov rows; nothing new was computed). (1) **Both stacking baselines are below the best single expert:** 54.9% against 61.2% (SpUNet) and 63.6% (mean of probabilities). (2) **Part of the gap is the class router_train never shows.** Bicyclist has no point in router_train, so both models learn never to predict it: IoU 0.0 on router_dev, where the experts reach 73.8% and 77.2% and their average 84.7%. One class at 0 instead of 73.8 costs 4.1 points of the 18-class mean. Baseline 6b was added on 13 Nov to avoid exactly this; it does not, because its network is free to push the class down and every training point rewards that. (3) **The rest is not explained by that class:** over the 17 classes that router_train does show, stacking has 58.1%, against 60.4% for SpUNet and 62.4% for the mean of probabilities. The largest losses against SpUNet are person (22.4 / 27.9 against 45.2), other-vehicle (30.6 against 47.9) and bicycle (32.7 / 34.5 against 46.3); the largest gain is parking (63.7 / 64.8 against 45.8). The training loss fell steadily. A likely reason, not tested: a classifier trained on the two sequences of router_train learns their class mix and their expert errors, which differ on sequence 06; an average of the experts cannot learn either. Not measured: the models' scores on router_train, and their router_dev scores during training. (4) **Gate 1** (§6): all its items are reported; its condition holds through averaging (+2.5 over the best single expert, oracle +10.4), so the project continues. (5) **Consequence for the primary claim, to be decided by the user:** the claim compares the router with the better stacking baseline. With stacking at 54.9%, a router that only matched plain averaging would pass that test by a wide margin, much of it on bicyclist. The claim is not changed here. Proposed, for the user to accept or reject before any router is trained: keep the primary rule as registered, and add a second pre-registered comparison of the router against the best baseline of any kind on router_dev (now baseline 2), reported beside it with the same decision rule, plus S4 for every method |
| 17 Nov | **DECISION by the user (answer "ok" to the proposal in the chat): a second pre-registered comparison is added to §6.** The primary claim and its rule are unchanged. Added: the router against the best baseline of any kind: among baselines 1 to 7 of §8 (each stacking variant, and baselines 2 and 3 both with and without temperatures), the one with the highest mean router_dev mIoU at Gate 2. That baseline is fixed at Gate 2 and is also the one compared on final_eval. The rule is the same, `mean(router) − mean(baseline) > max(range_router, range_baseline)`; a baseline that has no seeds has range 0. It is reported beside the primary result. Registered at a time when no router code existed and no router had been trained. What was known when it was registered: every number of the 15-17 Nov rows above, in particular stacking 6 and 6b at 54.9% with seed 0, the mean of probabilities at 63.6% and the oracle at 71.6% on router_dev. Consequence for the code: the stacking baselines need seeds 1 and 2 (molab cell 4, about 50 min, each run stops itself above 45 min) |
| 17 Nov | **Stacking baselines 6 and 6b, seeds 1 and 2** (the user ran cell 4; raw output: `scripts/molab/result/15_stacking_seeds_1_2.ipynb`, git-ignored). Same session as the seed-0 run, so both restores skipped. Each of the four models: 25,619 parameters, 13,960 steps, 8.9 to 9.5 min; runs stored under `router/runs/<method>-seed<N>/`. Training loss, first → last epoch: 6 seed 1: 0.9045 → 0.5858; 6 seed 2: 0.9022 → 0.5866; 6b seed 1: 0.7585 → 0.5816; 6b seed 2: 0.7574 → 0.5781. **router_dev (1,101 scans, 124,257,553 scored points), in the order 6 seed 1 / 6 seed 2 / 6b seed 1 / 6b seed 2: mIoU 55.2% / 55.1% / 54.8% / 54.9%; mIoU over the 17 router-side classes 58.5% / 58.3% / 58.0% / 58.1%; accuracy 87.6% / 87.6% / 87.7% / 87.5%; mIoU at 30 m and more 40.1% / 40.6% / 40.2% / 40.4%; ECE 4.44% / 4.45% / 4.54% / 4.30%; NLL 0.499 / 0.507 / 0.500 / 0.510; Brier 0.189 / 0.191 / 0.189 / 0.192.** IoU per class (%), same order: car 85.1 / 85.1 / 85.0 / 85.1; bicycle 34.9 / 32.8 / 31.8 / 34.0; motorcycle 40.4 / 46.3 / 38.6 / 37.5; truck 56.8 / 55.2 / 59.1 / 58.5; other-vehicle 30.3 / 29.6 / 29.4 / 30.6; person 28.7 / 24.0 / 22.6 / 27.1; **bicyclist 0.0 / 0.0 / 0.0 / 0.0**; motorcyclist n/a; road 89.0 / 88.9 / 88.9 / 89.1; parking 64.8 / 64.4 / 66.0 / 64.3; sidewalk 71.0 / 71.1 / 71.0 / 71.0; other-ground 1.2 / 0.7 / 1.0 / 0.6; building 91.1 / 91.2 / 91.4 / 91.2; fence 47.2 / 47.6 / 46.9 / 46.5; vegetation 79.1 / 79.2 / 79.3 / 79.2; trunk 62.1 / 62.7 / 62.3 / 62.7; terrain 83.8 / 83.5 / 83.7 / 83.4; pole 72.2 / 72.5 / 73.0 / 72.3; traffic-sign 56.7 / 56.2 / 55.8 / 55.2. mIoU per range bin (0-10, 10-20, 20-30, 30-40, 40+ m): 6 seed 1: 60.6, 53.2, 49.1, 41.8, 36.6; 6 seed 2: 59.4, 53.1, 49.9, 42.2, 37.1; 6b seed 1: 58.9, 53.1, 49.1, 41.7, 36.9; 6b seed 2: 58.8, 53.4, 49.6, 42.0, 36.8 |
| 17 Nov | **Stacking over seeds 0, 1, 2** (mean and range = max − min, computed by a script from the values the runs printed, which are rounded to 0.1; so each mean is good to about 0.05 and each range to 0.1; the exact values are in each run's `report.json` in the checkpoint repo, and the Gate 2 table will be computed from those). **Baseline 6: mIoU 54.9, 55.2, 55.1 → mean 55.1%, range 0.3. Baseline 6b: 54.9, 54.8, 54.9 → mean 54.9%, range 0.1.** Over the 17 router-side classes: 6 mean 58.3% (range 0.4), 6b mean 58.1% (range 0.1). At 30 m and more: 6 mean 40.2% (range 0.7), 6b mean 40.1% (range 0.7). ECE: 4.42% and 4.40%; NLL 0.502 and 0.499. What it shows: (1) the seed-0 result was not a bad draw: the six runs lie between 54.8% and 55.2%, 6.0 to 6.4 points below the best single expert (61.2%) and 8.4 to 8.8 below the mean of probabilities (63.6%); bicyclist is 0.0 in all six. (2) The overall number is stable across seeds, but single small classes are not: person ranges over 6.3 points for baseline 6 and 5.3 for 6b, motorcycle over 5.9 and 2.8. (3) The two variants cannot be told apart: their means differ by 0.2 points, within baseline 6's seed range of 0.3. By the rule of §6 the stacking variant of the primary claim is the one with the higher mean, on these numbers baseline 6; it is fixed at Gate 2. (4) For the primary rule the router's mean must exceed about 55.1% by more than the larger of the two seed ranges (0.3 for stacking). For the second comparison the best baseline so far is the mean of probabilities, 63.6% with range 0; baselines 4, 5 and 7 are not run yet |
| OPEN, 22 Nov | Neighbourhood context for router, stacking and AMVNet-style (§7) |
| OPEN, now | Instructor's policy on AI coding assistance |