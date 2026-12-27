# Running on molab

The [notebook cells](#cells-to-run-on-molab) that run everything, and the scripts they use.

These scripts record the molab hardware and run the day-1 checks of docs/PLAN.md §11. Each prints a short report and writes a JSON file under `results/day1/`.

| Script | Check | Changes anything? | Rough time |
| --- | --- | --- | --- |
| `day1.py` | runs the five scripts below in this order and prints one report | see below | about 10 min |
| `probe_env.py` | hardware, disks, installed packages | no | seconds |
| `install.py` | installs `requirements.txt` at the versions in `requirements.lock`; fails if torch's version or CUDA build changes | installs packages | about 1 min |
| `check_install.py` | (e) GPU, spconv, patched Pointcept imports, a few SpUNet steps on synthetic scans | clones Pointcept into `/tmp/upstream` | 2-5 min |
| `disk_test.py` | (c) writes, verifies and deletes 70 GiB | temporary files | 2-5 min |
| `heartbeat.py` | (d) background process survival | one small log in the persistent folder | more than 2 h, unattended |
| `job.py` | not a check: starts, shows and stops a long command as a background job | a log and a job record in the folder given by `--dir` | as long as the command |

Checks (a) and (b) are `scripts/check_zips.py` and `scripts/class_counts.py`. They need no GPU and were run on the laptop.

## Cells to run on molab

The notebook has six cells. Paste each block into its own cell. Cells 1 to 3 never change; cell 4 holds the commands of the current task, cell 5 shows the state of a background job, and cell 6 holds a short task that can run beside that job. When no job is running, cells 5 and 6 are empty. `tests/test_molab_cells.py` runs these exact cells through marimo, so copy them unchanged.

```python
# cell 1: setup. Runs once per session. The clone uses a GitHub token stored as the molab
# secret GITHUB_TOKEN (see "GitHub token" below).
import hashlib, os, shlex, subprocess, sys, urllib.request, urllib.error

TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
SECRETS = [os.environ.get(name, "").strip() for name in ("GITHUB_TOKEN", "HF_TOKEN", "KITTI_VELODYNE_URL")]
REPO = "/tmp/lidar-expert-routing"
PY = shlex.quote(sys.executable)                    # the notebook's own Python, so the scripts see its packages
PERSIST = shlex.quote(os.path.abspath("storage"))   # holds the job logs; it does not outlive the session (PLAN §3)

def hide(text):  # the secrets are never printed
    for secret in SECRETS:
        if secret:
            text = text.replace(secret, "***")
    return text

def sh(cmd, cwd=None):
    """Run a shell command and print its output while it runs."""
    if cwd and not os.path.isdir(cwd):
        print(f"not run: {cwd} does not exist (did the clone in cell 1 fail?)")
        return
    print(hide(f"$ {cmd}"), flush=True)
    proc = subprocess.Popen(cmd, shell=True, cwd=cwd, text=True, errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for line in proc.stdout:
        print(hide(line), end="", flush=True)
    if proc.wait() != 0:
        print(f"[exit code {proc.returncode}]")

def github(path):
    request = urllib.request.Request("https://api.github.com" + path,
                                     headers={"Authorization": "Bearer " + TOKEN, "User-Agent": "python"})
    try:
        return urllib.request.urlopen(request).status
    except urllib.error.HTTPError as err:
        return err.code

print("token length:", len(TOKEN), "| starts with:", TOKEN[:4] or "(empty)",
      "| fingerprint:", hashlib.sha256(TOKEN.encode()).hexdigest()[:8])  # changes whenever the secret's value changes
print("GitHub accepts the token:", github("/user"), "(200 = yes, 401 = no)")
print("token can read the repo: ", github("/repos/binswing/lidar-expert-routing"), "(200 = yes, 404 = no)")

if not os.path.isdir(REPO):
    sh(f"git clone https://x-access-token:{TOKEN}@github.com/binswing/lidar-expert-routing.git {REPO}")
```

```python
# cell 2: fetch the newest code. Run it whenever Claude says "pull".
sh("git pull", cwd=REPO)
```

```python
# cell 3: install the packages (about 1 minute). Needed once per session.
sh(f"{PY} scripts/molab/install.py", cwd=REPO)
INSTALLED = True
```

```python
# cell 4: the current task. Now: the example scans of the report (PLAN §11, §16 of 27 Dec): labelled scans for the data
# card, and where the router gains and loses against averaging on router_dev. Trains and scores nothing new, stores
# five small files under examples/ in the checkpoint repo. No background job. Not measured: probably a few minutes in a
# new session, most of them the two restores. The long block of letters at the end is the two pictures as text: leave it.
# Then download the notebook as: 29_example_scans.ipynb
INSTALLED  # makes marimo run cell 3 first
sh(f"{PY} -m pytest -q tests/test_example_scans.py"
   f" && {PY} scripts/restore_data.py --roles router_train router_dev"
   f" && {PY} scripts/restore_dumps.py --experts spunet cenet --roles router_dev"
   f" && {PY} scripts/example_scans.py --workers 16 --print-png", cwd=REPO)
```

```python
# cell 5: the last background job, the size control (ended 9 Dec). Not needed for the current task.
INSTALLED
sh(f"{PY} scripts/molab/job.py status --name size_control --dir {PERSIST}/jobs --lines 6", cwd=REPO)
```

```python
# cell 6: the tables of the neighbourhood ablation again, from the stored runs. Not needed for the current task.
INSTALLED
sh(f"{PY} scripts/neighbourhood.py --table", cwd=REPO)
```

What cells 4, 5 and 6 do now:

- Cell 4 runs the tests of the script, restores the scans of `router_train` and `router_dev` and both experts' outputs of `router_dev`, and runs `scripts/example_scans.py`. The script:
  - draws the middle scan of sequences 06, 09 and 10, coloured by class (`example_labels.png`);
  - compares the router of Gate 2 (seed 0) with the mean of probabilities at T = 1 on all 1,101 scans of `router_dev`; both must give their stored mIoU again, or it stops and draws nothing;
  - draws the scan with the router's largest gain, the median scan and the scan with its largest loss (`example_routing.png`), and prints what each picture holds;
  - stores the pictures, their LaTeX and the numbers under `examples/` in the checkpoint repo, and prints the pictures as text, so that the downloaded notebook carries them. `scripts/example_scans.py --unpack scripts/molab/result/29_example_scans.ipynb` turns them back into files on the laptop.
- Sequence 08 is not read. Cells 5 and 6 are left from the size control; they are not needed now.
- If something prints `STOP`, send the output as it is.

Earlier contents of cell 4, for the record (all safe to repeat):

- cells 4 to 6 of 9 Dec, the size control of the ablation per-point vs neighbourhood: `pytest tests/test_neighbourhood.py tests/test_router.py`, the two restores of `router_train` and `router_dev`, then `scripts/molab/job.py start --name size_control --dir {PERSIST}/jobs -- {PY} scripts/neighbourhood.py` (3 runs at width 92 in 33.7 min; 63.91%), `job.py status --name size_control` and `scripts/neighbourhood.py --table`.
- cells 4 to 6 of 9 Dec, the RQ2 ablation per-point vs neighbourhood on router_dev: `rm -rf /tmp/data_sparse /tmp/dumps_sparse`, `pytest tests/test_neighbourhood.py tests/test_router.py tests/test_stacking.py tests/test_amvnet.py`, the two restores of `router_train` and `router_dev`, then `scripts/molab/job.py start --name neighbourhood --dir {PERSIST}/jobs -- {PY} scripts/neighbourhood.py` (the statistics and 9 runs; the notebook is of a later session that found them stored), `job.py status --name neighbourhood` and `scripts/neighbourhood.py --table` (router +0.91 to 64.76%, baseline 7 +1.27, stacking +0.10).
- cells 4 to 6 of 9 Dec, RQ5 (the sparser sensor) on final_eval: `pytest tests/test_rq5.py tests/test_sparse.py tests/test_final_eval.py && scripts/restore_data.py --roles final_eval && scripts/molab/job.py start --name rq5 --dir {PERSIST}/jobs -- {PY} scripts/rq5.py run` (23.6 min; both passes stored once), `job.py status --name rq5` and `scripts/rq5.py table`.
- cell 4 of 9 Dec, the probe of RQ5's rule: `pytest tests/test_probe_rows.py && scripts/restore_data.py --roles router_dev && scripts/probe_rows.py --role router_dev --frames 40` (scans only, no label).
- cell 4 of 9 Dec, the reliability data: `pytest tests/test_final_eval.py -k reliability && scripts/final_eval.py --reliability` (from the stored scores; nothing scored again).
- cells 4 to 6 of 8 Dec, final_eval: `pytest tests/test_final_eval.py tests/test_calibration.py && scripts/restore_data.py --roles final_eval && scripts/molab/job.py start --name final_eval --dir {PERSIST}/jobs -- bash -c '...'` with `scripts/dump_spunet.py --run spunet-v1 --roles final_eval`, `scripts/dump_cenet.py --run cenet-v1 --roles final_eval` and `scripts/final_eval.py` (29.9 min, scored once), `job.py status --name final_eval` and `scripts/final_eval.py --table`.
- cells 4 to 6 of 19 Nov, the calibrators: `pytest tests/test_calibration.py`, `scripts/restore_data.py --roles router_dev`, `scripts/restore_dumps.py --experts spunet cenet --roles router_dev`, then one background job `scripts/molab/job.py start --name calibration --dir {PERSIST}/jobs -- {PY} scripts/fit_calibration.py` (20 methods in about 2 h), `job.py status --name calibration` and `scripts/fit_calibration.py --table`.
- cells 4 to 6 of 18 Nov, the RQ2 ablations: the ablation, router, feature and grid tests, the two restores, then one background job `scripts/molab/job.py start --name ablations --dir {PERSIST}/jobs -- {PY} scripts/ablations.py` (27 runs in 313.5 min), `job.py status --name ablations` and `scripts/ablations.py --table`.
- cell 4 of 18 Nov, Gate 2: `pytest tests/test_gate2.py tests/test_metrics.py tests/test_router_grid.py`, then `scripts/gate2.py` (no restore, no job; the primary rule holds, stored as `router/gate2.json`).
- cells 4 to 6 of 18 Nov, baseline 7 and the re-fit of baseline 4: the tests, the two restores, then one background job `scripts/molab/job.py start --name baseline7 --dir {PERSIST}/jobs -- bash -c ...` with `scripts/fit_weights.py`, `scripts/eval_fusion.py --role router_dev --temperatures results/router/temperatures.json --weights results/router/weights.json --store --force`, `scripts/train_amvnet.py --seed 0`, `--seed 1`, `--seed 2` (each `--max-minutes 60`) and `scripts/router_grid.py --table` (55.8 min; baseline 7 mean 62.14% mIoU on `router_dev`, baseline 4 59.62%).
- the pilot: `scripts/pack_data.py --sequences 4 --keep-originals /tmp/originals`, then `scripts/restore_data.py --sequences 4 --compare-with /tmp/originals`;
- the full data run of 13 Nov: `scripts/pack_data.py` (35 min for 53 shards), then `scripts/restore_data.py --roles expert_train router_train router_dev final_eval` (2 min, writes 57 GB to `/tmp/data`), then `SEMANTICKITTI_ROOT=/tmp/data/dataset python -m pytest -q tests/test_splits.py`;
- the SpUNet check of 14 Nov: `scripts/data_extent.py`, `scripts/train_spunet.py --until-epoch 1`, `scripts/dump_spunet.py --run spunet-v1 --roles router_dev --frames-per-role 10`, `scripts/check_dumps.py --experts spunet --roles router_dev`;
- the full SpUNet run of 14-15 Nov, as a background job: `scripts/molab/job.py start --name spunet --dir {PERSIST}/jobs -- {PY} scripts/train_spunet.py` (49 epochs in 4.2 h), and `scripts/data_extent.py`.
- the CENet check of 15 Nov: the test suite, `scripts/dump_spunet.py --run spunet-v1 --roles router_dev --frames-per-role 10` and `scripts/check_dumps.py --experts spunet --roles router_dev` on the finished SpUNet, `scripts/train_cenet.py --time-stages 300`, `scripts/train_cenet.py --until-epoch 1`, `scripts/dump_cenet.py --run cenet-v1 --roles router_dev --frames-per-role 10`, `scripts/check_dumps.py --experts cenet --roles router_dev`.
- cell 6 of 15 Nov, SpUNet on the dev split: `scripts/restore_data.py --roles router_dev`, `scripts/dump_spunet.py --run spunet-v1 --roles router_dev`, `scripts/check_dumps.py --experts spunet --roles router_dev`, `scripts/eval_expert.py --expert spunet --role router_dev` (61.2% mIoU).
- the full CENet run of 15-16 Nov, as a background job: `scripts/molab/job.py start --name cenet --dir {PERSIST}/jobs -- {PY} scripts/train_cenet.py` in cell 4 (rerun in each new session; 160 epochs, 23.5 h over three sessions), with cell 5 showing `scripts/molab/job.py status --name cenet --dir {PERSIST}/jobs` and `scripts/run_history.py --run cenet-v1`.
- cell 6 of 15 Nov, SpUNet's outputs stored: `scripts/restore_data.py --roles router_train router_dev`, `scripts/dump_spunet.py --run spunet-v1 --roles router_train router_dev`, `scripts/check_dumps.py --experts spunet --roles router_train router_dev`, `scripts/pack_dumps.py --expert spunet`, `scripts/restore_dumps.py --experts spunet --compare-with /tmp/dumps --no-write --workers 4`, `scripts/eval_expert.py --expert spunet --role router_dev` and `--role router_train`.
- cell 4 of 16 Nov, CENet's outputs stored: `scripts/restore_data.py --roles router_train router_dev`, `scripts/dump_cenet.py --run cenet-v1 --roles router_train router_dev --reuse-stored`, `scripts/check_dumps.py --experts cenet --roles router_train router_dev`, `scripts/pack_dumps.py --expert cenet`, `scripts/restore_dumps.py --experts cenet --compare-with /tmp/dumps --no-write --workers 4`, `scripts/eval_expert.py --expert cenet --role router_dev` and `--role router_train` (54.6% and 55.6% mIoU).
- cell 4 of 17 Nov, fusion without training: `scripts/restore_data.py --roles router_dev`, `scripts/restore_dumps.py --experts spunet cenet --roles router_dev`, `scripts/eval_fusion.py --role router_dev` (mean of probabilities 63.6% mIoU, oracle 71.6%).
- cell 4 of 17 Nov, temperatures: `scripts/restore_data.py --roles router_train router_dev`, `scripts/restore_dumps.py --experts spunet cenet`, `scripts/fit_temperatures.py` (T = 2.21 and 1.94), `scripts/eval_fusion.py --role router_dev --temperatures results/router/temperatures.json`.
- cell 4 of 17 Nov, router inputs: the router tests, `scripts/restore_data.py --roles router_train`, `scripts/restore_dumps.py --experts spunet cenet --roles router_train`, `scripts/fit_feature_stats.py`.
- cell 4 of 17 Nov, stacking with seed 0: the router tests, the two restores, `scripts/fit_feature_stats.py` (now with the 38 log-probabilities), `scripts/train_stacking.py --method stacking` and `--method stacking_residual` (54.9% mIoU on `router_dev` each).
- cell 4 of 17 Nov, stacking with seeds 1 and 2: the two restores, then `scripts/train_stacking.py --method stacking --seed 1`, `--seed 2`, `--method stacking_residual --seed 1`, `--seed 2` (over the three seeds: 54.9, 55.2, 55.1% for plain stacking and 54.9, 54.8, 54.9% for residual stacking).
- cell 4 of 18 Nov, baselines 4 and 5 and the stored fusion results: the tests, the two restores, `scripts/fit_weights.py`, `scripts/eval_fusion.py --role router_dev --store`, the same with `--temperatures ... --weights ... --store`, `scripts/router_grid.py --table` (baselines 4 and 5: 59.10% and 61.39% mIoU on `router_dev`).
- cells 4 to 6 of 17 Nov, the router grid: the router and grid tests, the two restores, then `scripts/molab/job.py start --name grid --dir {PERSIST}/jobs -- {PY} scripts/router_grid.py` (17 runs in 4.8 h as a background job), `job.py status --name grid` in cell 5 and `scripts/router_grid.py --table` in cell 6 (best mean 63.86% mIoU on `router_dev`).
- cell 4 of 17 Nov, the first router run: the router and stacking tests, the two restores, `scripts/train_stacking.py --method stacking` (reported from the checkpoint repo; nothing trained), `scripts/train_router.py --lambda-route 0.5 --tau 1` (63.7% mIoU on `router_dev`).

A background job is started, shown and stopped with `scripts/molab/job.py start|status|stop --name NAME --dir {PERSIST}/jobs`. While a job of that name runs, `start` starts nothing new. If `status` says `not running` before the work is finished (for example because molab ended the session), start it again: the training scripts carry on from the last uploaded checkpoint.

A later session gets its data with `scripts/restore_data.py --roles <the roles it needs>`.

### How marimo runs these cells

- marimo re-runs cells on its own. Running cell 1 also runs every cell that uses `sh`, so cells 2, 3 and 4 follow by themselves, and a notebook that restarts may run everything again. That is fine: every script here is safe to repeat (the data scripts skip what is already done).
- Running cell 2 (the pull) does not re-run cell 4. After a pull, run cell 4 yourself.
- A name can be defined in only one cell. Do not copy `sh`, or any `import` line, into another cell.
- If `/tmp/lidar-expert-routing` is gone when you come back, the session was reset and cell 1 clones the repo again.

### The day-1 checks (done on 13 Nov)

`day1.py` runs the environment checks of PLAN §11 in one go; results are in PLAN §3 and §16. To repeat them, use this as cell 4:

```text
INSTALLED
sh(f"{PY} scripts/molab/day1.py --persist {PERSIST}", cwd=REPO)
```

Steps can be chosen with `--only` or `--skip` (`probe`, `install`, `check`, `disk`, `heartbeat`). The heartbeat never starts twice: if its log already holds a run, only the status is printed. `sh(f"{PY} scripts/molab/heartbeat.py status --log {PERSIST}/heartbeat.log", cwd=REPO)` shows it at any time.

### Sending the results back

Either way works:

- Download the notebook as a Jupyter notebook (`.ipynb`) and save it in `scripts/molab/result/`. That file keeps what the cells printed. The Markdown download does not: it holds only the code.
- Or copy everything cell 4 printed and paste it into the chat.

File names: a running number and what the run was, `NN_what.ipynb`. The name for the current run is in the comment at the top of cell 4 or 5. So far (the first four were named before this rule):

| File | Run |
| --- | --- |
| `task2.ipynb` | day-1 checks (c), (d), (e), 13 Nov |
| `day_1_checks.ipynb` | data pipeline pilot on sequence 04, 13 Nov |
| `data.ipynb` | sequences 00-10 packed and restored, 13 Nov |
| `SpUNet_check.ipynb` | SpUNet checks and first epoch, 14 Nov |
| `05_spunet_full_run.ipynb` | SpUNet epochs 2 to 50, 14-15 Nov |
| `06_cenet_check.ipynb` | CENet checks, timing and first epoch; alignment test of the finished SpUNet, 15 Nov |
| `07_cenet_full_run.ipynb` | CENet epochs 2 to 160, 15-16 Nov (saved in a later session: the history of all 160 epochs) |
| `08_spunet_dev_scores.ipynb` | SpUNet outputs and scores on `router_dev`, 15 Nov; also the CENet history up to epoch 11 |
| `09_spunet_outputs_stored.ipynb` | SpUNet outputs for `router_train` and `router_dev` stored in the outputs repo and scored, 15 Nov |
| `10_cenet_outputs_stored.ipynb` | CENet outputs for both roles written, stored and scored, 16 Nov |
| `11_fusion_without_training.ipynb` | both averages and the oracle on `router_dev`, 17 Nov |
| `12_temperatures.ipynb` | the two temperatures fitted on `router_train`; fusion scores on `router_dev` with them, 17 Nov |
| `13_router_inputs.ipynb` | mean and spread of the router's 13 inputs on `router_train`, 17 Nov |
| `14_stacking_seed0.ipynb` | baselines 6 and 6b, seed 0: trained on `router_train`, scored on `router_dev`, 17 Nov |
| `15_stacking_seeds_1_2.ipynb` | baselines 6 and 6b with seeds 1 and 2, 17 Nov |
| `16_router_first_run.ipynb` | the first router run: lambda_route 0.5, tau 1, seed 0 (63.7% mIoU on `router_dev`), 17 Nov |
| `17_router_grid.ipynb` | the other 17 runs of the router grid as a background job, and the tables of all 18 (best mean 63.86% mIoU on `router_dev`), 17 Nov |
| `18_fixed_weight_baselines.ipynb` | baselines 4 and 5 fitted; exact `router_dev` scores of every method with fixed weights stored (plain average 63.65%, baselines 4 and 5 59.10% and 61.39%); the grid table with both comparisons, 18 Nov |
| `19_baseline7.ipynb` | baseline 7 with three seeds (mean 62.14% mIoU on `router_dev`) and the re-fit of baselines 4 and 5 (59.62% and 61.39%) as a background job; the grid table with every baseline, 18 Nov |
| `20_gate2.ipynb` | the Gate 2 summary on `router_dev`: the three choices, both rules (both hold), the block bootstrap and gap closed, 18 Nov |
| `21_ablations.ipynb` | the RQ2 ablations: 27 runs around the router of Gate 2 as a background job, and their tables (four of the removals lower by the rule; no balance loss changes nothing; τ 0.1 to 4 gives 63.78% to 63.94%), 313.5 min, 18 Nov |
| `22_calibration.ipynb` | the calibrators of baseline 8 and the calibration head, fitted on `router_dev` for the 20 methods as a background job (fitted on 19 Nov, about 2 h; this notebook is of a later session that found all 20 stored), and their tables |
| `23_final_eval.ipynb` | the single evaluation on `final_eval`: both experts' outputs for sequence 08, every method scored once and stored (29.9 min), and the result: router 64.59%, stacking 54.44%, plain average 65.64%, 8 Dec |
| `24_reliability.ipynb` | the data of the reliability diagrams, from the stored final_eval scores, 9 Dec |
| `25_probe_rows.ipynb` | the probe of RQ5's rule on router_dev scans: the odd rows of CENet's range image hold about half the points (median 49.8%), unevenly by range; the point order gives the laser lines in most scans, 9 Dec |
| `26_rq5.ipynb` | RQ5 on final_eval: both passes (full and sparse input on the kept points) as a background job (23.6 min), and the table: every method loses 2.59 to 6.06 mIoU points, the router 3.48, the plain average 4.23, 9 Dec |
| `27_neighbourhood.ipynb` | the RQ2 ablation per-point vs neighbourhood on router_dev: the statistics of the 76 inputs and 9 runs as a background job (this notebook is of a later session that found all 9 stored), and their tables (router +0.91 to 64.76%, baseline 7 +1.27, stacking +0.10), 9 Dec |
| `28_size_control.ipynb` | the size control of that ablation: the per-point router of Gate 2 with both hidden layers 92 wide (10,030 parameters), seeds 0, 1, 2, as a background job (33.7 min), and the tables (width 92: 63.91%, +0.05, within the ranges; the neighbourhood router 0.86 points above it), 9 Dec |
| `29_example_scans.ipynb` | the example scans of the report: labelled scans of sequences 06, 09 and 10, and the router against averaging on three `router_dev` scans chosen by rule (both stored mIoU values reproduced; largest gain +18.39 points of accuracy in 06/000902, median +0.05, largest loss -7.55 in 06/000416), 27 Dec |

`scripts/molab/result/` is git-ignored.

### GitHub token

The three lines printed before the clone tell you what is wrong if it fails:

| Printed | Meaning | Fix |
| --- | --- | --- |
| starts with `(empty)` | molab does not expose the secret | add the secret named exactly `GITHUB_TOKEN`, then restart the notebook |
| accepts the token: 401 | GitHub does not know this value | it is not a token (a password does not work), or it was mistyped, expired or revoked: create a new one |
| 401 again, and the fingerprint is the same as before you changed the secret | the notebook still holds the old value | restart the notebook so it reloads its secrets |
| can read the repo: 404 | the token is valid but has no access to this repo | recreate it with the settings below |

To create the token: GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. Resource owner `binswing`; Repository access "Only select repositories" → `lidar-expert-routing`; Repository permissions → Contents: Read-only. Copy the value (it starts with `github_pat_`) into the molab secret. It is shown only once.
