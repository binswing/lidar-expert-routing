# molab probes (day-1 checks)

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

The notebook has six cells. Paste each block into its own cell. Cells 1 to 3 never change; cell 4 holds the commands of the current task, cell 5 shows the state of a background job, and cell 6 holds a short task that can run beside that job. `tests/test_molab_cells.py` runs these exact cells through marimo, so copy them unchanged.

```python
# cell 1: setup. Runs once per session. The repo is private, so this needs a GitHub
# token stored as the molab secret GITHUB_TOKEN (see "GitHub token" below).
import hashlib, os, shlex, subprocess, sys, urllib.request, urllib.error

TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
SECRETS = [os.environ.get(name, "").strip() for name in ("GITHUB_TOKEN", "HF_TOKEN", "KITTI_VELODYNE_URL")]
REPO = "/tmp/LiDAR_seg_test"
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
print("token can read the repo: ", github("/repos/binswing/LiDAR_seg_test"), "(200 = yes, 404 = no)")

if not os.path.isdir(REPO):
    sh(f"git clone https://x-access-token:{TOKEN}@github.com/binswing/LiDAR_seg_test.git {REPO}")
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
# cell 4: the current task. Now: the full training run of the range-image expert, CENet, as a background job (PLAN §5.2).
# About 23 hours on the GPU, so it needs two or three sessions. Start it only once that is agreed in the chat.
INSTALLED  # makes marimo run cell 3 first
sh(f"{PY} -m experts.upstream", cwd=REPO)
sh(f"{PY} scripts/restore_data.py --roles expert_train", cwd=REPO)
sh(f"{PY} scripts/molab/job.py start --name cenet --dir {PERSIST}/jobs -- {PY} scripts/train_cenet.py", cwd=REPO)
```

```python
# cell 5: look at the background job. Run it whenever you want to see how far it is.
# When it shows "160 epochs done of 160" and "ended ..., exit code 0", download the notebook as: 07_cenet_full_run.ipynb
INSTALLED
sh(f"{PY} scripts/molab/job.py status --name cenet --dir {PERSIST}/jobs --lines 6", cwd=REPO)
sh(f"{PY} scripts/run_history.py --run cenet-v1", cwd=REPO)
sh(f"grep -h -e '=== job' {PERSIST}/jobs/cenet.log", cwd=REPO)
```

```python
# cell 6: a short task beside the background job. Now: store the voxel expert's outputs in the private outputs repo (PLAN §5.3).
# About 25 minutes; uploads 18.4 GB. Run it only once that is agreed in the chat.
# Download the notebook afterwards as: 09_spunet_outputs_stored.ipynb
INSTALLED
sh(f"{PY} scripts/restore_data.py --roles router_train router_dev", cwd=REPO)
sh(f"{PY} scripts/dump_spunet.py --run spunet-v1 --roles router_train router_dev", cwd=REPO)
sh(f"{PY} scripts/check_dumps.py --experts spunet --roles router_train router_dev", cwd=REPO)
sh(f"{PY} scripts/pack_dumps.py --expert spunet", cwd=REPO)
sh(f"{PY} scripts/restore_dumps.py --experts spunet --compare-with /tmp/dumps --no-write --workers 4", cwd=REPO)
sh(f"{PY} scripts/eval_expert.py --expert spunet --role router_dev", cwd=REPO)
sh(f"{PY} scripts/eval_expert.py --expert spunet --role router_train", cwd=REPO)
```

What cells 4, 5 and 6 do now:

- Cell 4 prepares the session (patched upstream code, `expert_train` on disk) and starts `scripts/train_cenet.py` as a background job. The job continues the run `cenet-v1` from its last checkpoint in the private checkpoint repo (epoch 1 was trained on 15 Nov) and uploads a checkpoint after every epoch. The cell returns after about half a minute; the job keeps running when the cell has finished and the tab is closed.
- Cell 5 shows whether the job is running and the last lines of its log; then every finished epoch of the run, read by `scripts/run_history.py` from the run's saved state (`state.json`, uploaded with every checkpoint), with a note wherever training paused, and whether the checkpoint repo holds the same epochs as this session's disk; then the starts and ends of the job in this session.
- The job's log covers the current session only: the `storage` folder does not survive a new session (seen on 15 Nov, PLAN §3). Nothing is lost by that: the checkpoint and the epoch records are in the checkpoint repo. Only a comment changed in cell 1 for this, so the cell in the notebook can stay as it is.
- The run needs about 23 hours (8 h for stage 1, 4.6 h for stage 2, 10 h for stage 3; projected from 300 steps per stage on 15 Nov), and a molab session lasts at most 12. **Whenever cell 5 says `not running` before epoch 160 is done, run cell 4 again**: the job carries on from the last uploaded checkpoint. At most one epoch is lost (5 to 20 minutes).
- Running cell 4 while the job is running starts nothing new.
- To stop the job on purpose: `sh(f"{PY} scripts/molab/job.py stop --name cenet --dir {PERSIST}/jobs", cwd=REPO)`.
- Cell 6 is independent of the job and may run while it trains (both use the GPU; the job gets a little slower for those minutes). Pull first (cell 2); pulling does not disturb a running job. What it does now, step by step:
  1. puts the scans of `router_train` and `router_dev` on the disk (10 GB);
  2. writes the finished SpUNet model's outputs for all 3,893 scans of the two roles to `/tmp/dumps` (18.4 GB; frames that are already there are skipped), and repeats the alignment test on 10 frames per role;
  3. `scripts/pack_dumps.py` packs them into 41 shards of up to 100 frames and uploads them to the private outputs repo, one commit per shard, then the manifest. If it is interrupted, running the cell again finishes the upload;
  4. `scripts/restore_dumps.py --compare-with /tmp/dumps --no-write` downloads every shard again and compares it bit for bit with the files on the disk, without writing a second copy;
  5. scores the outputs on `router_dev` and on `router_train`, now with recall, precision and the main confusion of every class.
- Disk: with the training data of the CENet job this needs about 67 GB in `/tmp`; 70 GiB (75 GB) were tested on 13 Nov.
- A later session gets the stored outputs back with `scripts/restore_dumps.py --experts spunet` (and `cenet` once it is stored).

Earlier contents of cell 4, for the record (all safe to repeat):

- the pilot: `scripts/pack_data.py --sequences 4 --keep-originals /tmp/originals`, then `scripts/restore_data.py --sequences 4 --compare-with /tmp/originals`;
- the full data run of 13 Nov: `scripts/pack_data.py` (35 min for 53 shards), then `scripts/restore_data.py --roles expert_train router_train router_dev final_eval` (2 min, writes 57 GB to `/tmp/data`), then `SEMANTICKITTI_ROOT=/tmp/data/dataset python -m pytest -q tests/test_splits.py`;
- the SpUNet check of 14 Nov: `scripts/data_extent.py`, `scripts/train_spunet.py --until-epoch 1`, `scripts/dump_spunet.py --run spunet-v1 --roles router_dev --frames-per-role 10`, `scripts/check_dumps.py --experts spunet --roles router_dev`;
- the full SpUNet run of 14-15 Nov, as a background job: `scripts/molab/job.py start --name spunet --dir {PERSIST}/jobs -- {PY} scripts/train_spunet.py` (49 epochs in 4.2 h), and `scripts/data_extent.py`.
- the CENet check of 15 Nov: the test suite, `scripts/dump_spunet.py --run spunet-v1 --roles router_dev --frames-per-role 10` and `scripts/check_dumps.py --experts spunet --roles router_dev` on the finished SpUNet, `scripts/train_cenet.py --time-stages 300`, `scripts/train_cenet.py --until-epoch 1`, `scripts/dump_cenet.py --run cenet-v1 --roles router_dev --frames-per-role 10`, `scripts/check_dumps.py --experts cenet --roles router_dev`.
- cell 6 of 15 Nov, SpUNet on the dev split: `scripts/restore_data.py --roles router_dev`, `scripts/dump_spunet.py --run spunet-v1 --roles router_dev`, `scripts/check_dumps.py --experts spunet --roles router_dev`, `scripts/eval_expert.py --expert spunet --role router_dev` (61.2% mIoU).

A background job is started, shown and stopped with `scripts/molab/job.py start|status|stop --name NAME --dir {PERSIST}/jobs`. While a job of that name runs, `start` starts nothing new. If `status` says `not running` before the work is finished (for example because molab ended the session), start it again: the training scripts carry on from the last uploaded checkpoint.

A later session gets its data with `scripts/restore_data.py --roles <the roles it needs>`.

### How marimo runs these cells

- marimo re-runs cells on its own. Running cell 1 also runs every cell that uses `sh`, so cells 2, 3 and 4 follow by themselves, and a notebook that restarts may run everything again. That is fine: every script here is safe to repeat (the data scripts skip what is already done).
- Running cell 2 (the pull) does not re-run cell 4. After a pull, run cell 4 yourself.
- A name can be defined in only one cell. Do not copy `sh`, or any `import` line, into another cell.
- If `/tmp/LiDAR_seg_test` is gone when you come back, the session was reset and cell 1 clones the repo again.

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
| `07_cenet_full_run.ipynb` | CENet epochs 2 to 160 (next, cells 4 and 5) |
| `08_spunet_dev_scores.ipynb` | SpUNet outputs and scores on `router_dev`, 15 Nov; also the CENet history up to epoch 11 |
| `09_spunet_outputs_stored.ipynb` | SpUNet outputs for `router_train` and `router_dev` stored in the outputs repo and scored (next, cell 6) |

`scripts/molab/result/` is git-ignored.

### GitHub token

The three lines printed before the clone tell you what is wrong if it fails:

| Printed | Meaning | Fix |
| --- | --- | --- |
| starts with `(empty)` | molab does not expose the secret | add the secret named exactly `GITHUB_TOKEN`, then restart the notebook |
| accepts the token: 401 | GitHub does not know this value | it is not a token (a password does not work), or it was mistyped, expired or revoked: create a new one |
| 401 again, and the fingerprint is the same as before you changed the secret | the notebook still holds the old value | restart the notebook so it reloads its secrets |
| can read the repo: 404 | the token is valid but has no access to this repo | recreate it with the settings below |

To create the token: GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. Resource owner `binswing`; Repository access "Only select repositories" → `LiDAR_seg_test`; Repository permissions → Contents: Read-only. Copy the value (it starts with `github_pat_`) into the molab secret. It is shown only once.
