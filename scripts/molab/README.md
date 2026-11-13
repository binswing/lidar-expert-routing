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

Checks (a) and (b) are `scripts/check_zips.py` and `scripts/class_counts.py`. They need no GPU and were run on the laptop.

## Cells to run on molab

The notebook has four cells. Paste each block into its own cell. Cells 1 to 3 never change; cell 4 holds the command of the current task. `tests/test_molab_cells.py` runs these exact cells through marimo, so copy them unchanged.

```python
# cell 1: setup. Runs once per session. The repo is private, so this needs a GitHub
# token stored as the molab secret GITHUB_TOKEN (see "GitHub token" below).
import hashlib, os, shlex, subprocess, sys, urllib.request, urllib.error

TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
SECRETS = [os.environ.get(name, "").strip() for name in ("GITHUB_TOKEN", "HF_TOKEN", "KITTI_VELODYNE_URL")]
REPO = "/tmp/LiDAR_seg_test"
PY = shlex.quote(sys.executable)                    # the notebook's own Python, so the scripts see its packages
PERSIST = shlex.quote(os.path.abspath("storage"))   # the folder that survives between sessions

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
# cell 4: the current task. Now: pack sequences 00-10, then restore and check all of it (PLAN §12).
# It reads 45.6 GB and uploads 22.8 GB, so run it only once that is agreed in the chat.
INSTALLED  # makes marimo run cell 3 first
sh(f"{PY} -m pytest -q", cwd=REPO)
sh(f"{PY} scripts/pack_data.py", cwd=REPO)
sh(f"{PY} scripts/restore_data.py --roles expert_train router_train router_dev final_eval", cwd=REPO)
sh(f"SEMANTICKITTI_ROOT=/tmp/data/dataset {PY} -m pytest -q tests/test_splits.py", cwd=REPO)
```

What cell 4 does now, with times estimated from the pilot of 13 Nov (not measured for the full set):

| Step | What | Rough time |
| --- | --- | --- |
| `pytest` | the test suite | 15 s |
| `pack_data.py` | downloads the label zip if the session is new (179 MB from a slow server), reads the scans of 00-10, uploads 53 shards; sequence 04 is already there and is skipped | up to 12 min + 31 min + 5 min |
| `restore_data.py` | downloads all 54 shards, checks each against its sha256, writes 57 GB in KITTI layout to `/tmp/data`, checks every file and every split | a few minutes |
| `pytest tests/test_splits.py` | the split tests, now including the frame counts on disk | seconds |

If the cell stops half-way (closed session, network error), run it again: finished shards are skipped.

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
