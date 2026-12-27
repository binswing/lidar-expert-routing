# Per-point expert routing for LiDAR semantic segmentation

Course project for CO3117 Machine Learning.

A LiDAR scan is a cloud of about 120,000 3D points measured by a rotating laser sensor on a car. Semantic segmentation gives every point a class, such as car, road or person. We train two networks ("experts") that see the scan in different ways, freeze them, and train a small **router** that decides, for each point, how much to trust each expert.

**The question:** does this routing beat simpler ways of combining the same two experts?

**The answer:** it clearly beats a stacking network that gets the same inputs, but it does not beat plainly averaging the two experts. It is the best method for points 30 m or more away.

[Results](#results) · [Method](#method) · [Protocol](#protocol) · [Reproduce](#reproduce) · [Repository layout](#repository-layout) · [Report (PDF)](report/ML_261.pdf) · [Plan and decision log](docs/PLAN.md)

## Results

mIoU in %, the mean over classes of how well the predicted and true points of a class overlap. Higher is better. Learned methods are means over three seeds.

| Method | Development split | Test sequence 08 | Test, 30 m or more |
| --- | ---: | ---: | ---: |
| SpUNet alone (voxel expert) | 61.17 | 63.05 | 47.95 |
| CENet alone (range-image expert) | 54.59 | 59.87 | 38.80 |
| Mean of probabilities | 63.65 | **65.64** | 46.77 |
| Mean of log-probabilities | 62.50 | 65.31 | 45.54 |
| Class-wise weights | 59.62 | 63.17 | 44.79 |
| Global weights | 61.39 | 63.63 | 43.55 |
| Stacking network | 55.06 | 54.44 | 42.09 |
| Residual stacking network | 54.87 | 54.12 | 42.12 |
| AMVNet-style refinement | 62.14 | 64.92 | 45.20 |
| **Router (ours)** | **63.86** | 64.59 | **49.17** |
| *Oracle: the better expert at every point, uses the labels* | *71.57* | *73.25* | |

- **Router against stacking (the claim fixed in advance): holds on both splits**, by 8.79 and 10.15 points. Stacking is a weak opponent here: it scores below SpUNet alone, partly because two classes are missing from its training data.
- **Router against plain averaging: no gain.** It is 0.21 points ahead on the development split and 1.05 behind on the test sequence. Both 95% bootstrap intervals include zero. Almost all of the test deficit is one class, truck.
- **Sparser sensor:** with half of the laser rows removed, the router loses 3.48 points and averaging 4.23, but averaging stays ahead (61.54 against 61.14).
- **Neighbouring points help:** given the experts' predictions at each point's 15 nearest neighbours, the router gains 0.91 points on the development split. This version was not run on the test sequence.
- **Cost:** 5,186 parameters and 3.1 ms per scan on top of the experts.

![Three scans seen from above, one per row: labels, which expert is right, the router's weight, and the router against averaging](report/example_routing.png)

*Three development scans from above: the router's largest gain over averaging, the median scan, and its largest loss. Columns: true classes; which expert is right (blue SpUNet, orange CENet, grey both, black neither); the router's weight (blue towards SpUNet, orange towards CENet); router against averaging (green only the router right, pink only averaging right).*

## Method

**Experts**, trained from scratch and then frozen:

- **SpUNet** is a sparse 3D convolutional U-Net on a 5 cm voxel grid.
- **CENet** unrolls the scan into a 64 × 2048 image, one pixel per laser direction, and segments it with a 2D network.

**Router:** a small network `g` that gives each expert `k` a weight at each point `i`. The prediction is the weighted sum of the experts' class distributions, each softened by a fitted temperature `T_k`:

    p_i(c) = Σ_k w_ik · softmax(logp_ik / T_k)_c        w_i = softmax(g(s_i))

Its 13 inputs `s_i` are each expert's confidence, entropy and top-2 margin; whether and how much the experts disagree; the point's range, elevation angle, intensity and local density; and a flag for points hidden in the range image.

**Loss:** `L = L_seg + λ_r · L_route + λ_b · L_bal`

- `L_seg`: class-weighted cross-entropy plus Lovász-Softmax on the fused prediction.
- `L_route`: pulls the weights towards the expert that gave the true class more probability.
- `L_bal`: keeps the router from collapsing onto one expert within a range of distances. It never became active in our runs.

Details are in [PLAN §7](docs/PLAN.md), the baselines in §8 and the exact metric definitions in §9.

## Protocol

The data is SemanticKITTI, sequences 00 to 10. Each sequence is one drive and has exactly one role, so near-identical consecutive scans never end up in two roles.

| Role | Sequences | Scans | Used for |
| --- | --- | ---: | --- |
| `expert_train` | 00-05, 07 | 15,237 | training the two experts |
| `router_train` | 09, 10 | 2,792 | training the router and the learned baselines; fitting temperatures |
| `router_dev` | 06 | 1,101 | choosing settings; fitting calibrators |
| `final_eval` | 08 | 4,071 | the test sequence, after everything is frozen |

- The router never trains on a scan the experts trained on. The code raises an error if one appears.
- No public checkpoints are used, because they were trained on our router and development sequences.
- Every method was scored once on sequence 08. The sparser-sensor test ran on it afterwards and changed no choice.
- `router_train` has no bicyclist and no motorcyclist points, which handicaps the methods trained on it.

**Claim, fixed on 9 Nov 2026 before any result:** the router's mIoU beats stacking on `router_dev` and `final_eval`. It counts as beaten only if the difference of the means is larger than the spread over seeds:

    mean(router) − mean(stacking) > max(range(router), range(stacking))        range = max − min over seeds 0, 1, 2

Two changes were made later. On 13 Nov, before any result existed, "stacking" became the better of the two stacking variants on `router_dev`. On 17 Nov, after the first stacking results but before any router was trained, a second comparison was added: the router against the best baseline of any kind. Every decision is dated in [PLAN §16](docs/PLAN.md).

## Reproduce

Everything ran in molab notebooks with one NVIDIA RTX PRO 6000 (96 GB). A session lasts at most 12 hours and keeps nothing, so data, expert outputs and checkpoints are stored in Hugging Face repos. The notebook cells are in [scripts/molab/README.md](scripts/molab/README.md).

Our trained checkpoints are public: [b1nswing/lidar-routing-checkpoints](https://huggingface.co/b1nswing/lidar-routing-checkpoints). The repos with the data and the experts' outputs stay private, because we cannot redistribute the data. To repeat the runs, start from step 1 with your own repos.

### Set up

1. **Get the data.** We cannot redistribute it. Register at [cvlibs.net](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) for the KITTI odometry Velodyne scans, and get the labels from [semantic-kitti.org](http://www.semantic-kitti.org/dataset.html).
2. **Create three private Hugging Face repos** and put their names in [configs/storage.yaml](configs/storage.yaml).
3. **Set two environment variables:** `HF_TOKEN`, and `KITTI_VELODYNE_URL` with your own download link. Never put them in code.

In every new session, install the exact package versions and restore what the step needs:

```bash
python scripts/molab/install.py
python scripts/restore_data.py --roles router_train router_dev
python scripts/restore_dumps.py --experts spunet cenet --roles router_train router_dev
```

### Run

Run the steps in order. Every script stores its result, reports it again when called a second time, and stops if its inputs do not fit together. Start the long ones as background jobs with `scripts/molab/job.py`. The times are ours.

**1. Data and experts**

```bash
python scripts/pack_data.py                                   # sequences 00-10 into your data repo, 35 min
python scripts/restore_data.py --roles expert_train
python scripts/train_spunet.py                                # 4.3 h
python scripts/train_cenet.py                                 # 23.5 h over three sessions, resumes by itself
```

**2. The experts' outputs**

```bash
python scripts/dump_spunet.py --run spunet-v1 --roles router_train router_dev
python scripts/dump_cenet.py --run cenet-v1 --roles router_train router_dev
python scripts/check_dumps.py --experts spunet cenet --roles router_train router_dev
python scripts/pack_dumps.py --expert spunet
python scripts/pack_dumps.py --expert cenet
```

**3. Baselines and router on the development split**

```bash
python scripts/fit_temperatures.py
python scripts/fit_feature_stats.py
python scripts/fit_weights.py                                 # class-wise and global weights
python scripts/eval_fusion.py --role router_dev --store
python scripts/eval_fusion.py --role router_dev --store \
    --temperatures results/router/temperatures.json --weights results/router/weights.json
for S in 0 1 2; do
    python scripts/train_stacking.py --method stacking --seed $S
    python scripts/train_stacking.py --method stacking_residual --seed $S
    python scripts/train_amvnet.py --seed $S
done
python scripts/router_grid.py                                 # 18 router runs, 4.8 h
python scripts/gate2.py                                       # fixes the router, the stacking variant, the best baseline
```

**4. Ablations, calibration and example scans**

```bash
python scripts/ablations.py                                   # 27 runs, 5.2 h
python scripts/neighbourhood.py                               # 12 runs, 3.2 h of training
python scripts/fit_calibration.py                             # 20 methods, 2 h
python scripts/example_scans.py                               # 1 min
```

**5. The test sequence**

```bash
python scripts/restore_data.py --roles final_eval
python scripts/dump_spunet.py --run spunet-v1 --roles final_eval
python scripts/dump_cenet.py --run cenet-v1 --roles final_eval
python scripts/final_eval.py                                  # 30 min; refuses to score sequence 08 twice
python scripts/rq5.py run                                     # the sparser sensor, 24 min
```

### Where the report's numbers come from

| In the report | Printed by |
| --- | --- |
| Tables 1, 2 | `scripts/make_splits.py`, `scripts/class_counts.py` |
| Tables 3, 4 | `scripts/router_grid.py --table`, `scripts/gate2.py` |
| Tables 5, 8, 9; Figs. 2, 3 | `scripts/final_eval.py --table` |
| Table 6 | `scripts/ablations.py --table` |
| Table 7 | `scripts/neighbourhood.py --table` |
| Table 10 | `scripts/rq5.py table` |
| Figs. 1, 4 | `scripts/example_scans.py` |
| Fig. 5 | `scripts/final_eval.py --reliability` |

### Tests

```bash
python -m pytest
```

The tests use made-up data. Those that need torch, scipy or the experts' code are skipped if it is missing.

## Repository layout

| Folder | Contents |
| --- | --- |
| [docs/PLAN.md](docs/PLAN.md) | the plan, with a dated log of every decision and run (§16) |
| [report/](report/README.md) | the report as a [PDF](report/ML_261.pdf) and in LaTeX, and how to compile it |
| [configs/](configs) | class map, metric settings, storage repos |
| [data/](data) | the split definition, the scan lists and the point counts per class; no scans |
| [protocol/](protocol) | the splits and the guard against leakage, the storage formats, the sparser sensor |
| [experts/](experts/README.md) | the pinned upstream versions of SpUNet and CENet, our patches and settings |
| [router/](router) | router inputs, models, losses and training; the baselines; calibration |
| [eval/](eval) | the metrics |
| [scripts/](scripts) | every step above; each file starts with what it does |
| [scripts/molab/](scripts/molab/README.md) | the notebook cells, installation and background jobs |
| [tests/](tests) | the test suite |

## Licence and reused code

The code in this repository is released under the [MIT licence](LICENSE). The sources below keep their own licences and copyright, including the parts of them that appear in the patch files.

Each expert is a pinned upstream version, downloaded at installation, plus a patch file in [experts/](experts/README.md). Everything not listed here was written for this project.

| Source | Licence | What we use |
| --- | --- | --- |
| [Pointcept](https://github.com/Pointcept/Pointcept) | MIT | SpUNet: model, settings and training loop, with `experts/pointcept.patch` |
| [CENet](https://github.com/huixiancheng/CENet) | MIT | CENet: model, losses and training loop, with `experts/cenet.patch`; its nearest-neighbour clean-up is re-implemented |
| [semantic-kitti-api](https://github.com/PRBonn/semantic-kitti-api) | MIT | the class map and the class colours, copied unchanged |
| [Calib3D](https://github.com/worldbench/Calib3D) | Apache-2.0 | the DeptS calibration method, re-implemented in `router/calibration.py` |
| [Lovász-Softmax](https://arxiv.org/abs/1705.08790) (Berman et al., CVPR 2018) | paper | the loss, written from the paper in `router/losses.py` |

The MIT licence does not cover the data or the pictures of scans in `report/`: SemanticKITTI is licensed CC BY-NC-SA, for non-commercial use. If you use it, cite SemanticKITTI (Behley et al., ICCV 2019) and KITTI (Geiger et al., CVPR 2012).
