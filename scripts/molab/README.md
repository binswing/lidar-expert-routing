# molab probes (day-1 checks)

These scripts record the molab hardware and run the day-1 checks of docs/PLAN.md §11. Each prints a short report and writes a JSON file under `results/day1/`. Paste the printed reports back into the coding session.

| Script | Check | Changes anything? | Rough time |
| --- | --- | --- | --- |
| `probe_env.py` | hardware, disks, installed packages | no | seconds |
| `install.py` | installs `requirements.txt` with the preinstalled torch pinned | installs packages | 1-3 min |
| `check_install.py` | (e) GPU, spconv, patched Pointcept imports, a few SpUNet steps on synthetic scans | clones Pointcept into `/tmp/upstream` | 2-5 min |
| `disk_test.py` | (c) writes, verifies and deletes 70 GiB | temporary files | 2-5 min |
| `heartbeat.py` | (d) background process survival | one small log | more than 2 h, unattended |

Checks (a) and (b) are `scripts/check_zips.py` and `scripts/class_counts.py`. They need no GPU and were run on the laptop.

## Cells to run on molab

Run these as separate cells, in this order. The helper prints each command's output.

```python
# cell 1: helper + get the code. The repo is private, so this needs a GitHub token
# stored as the molab secret GITHUB_TOKEN (a fine-grained token with read access to this repo).
import os, subprocess

def sh(cmd, cwd=None):
    print(f"$ {cmd.replace(os.environ.get('GITHUB_TOKEN', '~'), '***')}")
    out = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    print(out.stdout + out.stderr)

REPO = "/tmp/LiDAR_seg_test"
if not os.path.isdir(REPO):
    sh(f"git clone https://x-access-token:{os.environ['GITHUB_TOKEN']}@github.com/binswing/LiDAR_seg_test.git {REPO}")
else:
    sh("git pull", cwd=REPO)
```

```python
# cell 2: what does the machine have? (read-only)
sh("python scripts/molab/probe_env.py", cwd=REPO)
```

```python
# cell 3: install the requirements; torch must stay untouched
sh("python scripts/molab/install.py", cwd=REPO)
```

```python
# cell 4: check (e)
sh("python scripts/molab/check_install.py", cwd=REPO)
```

```python
# cell 5: check (c)
sh("python scripts/molab/disk_test.py --dir /tmp/disk_test --gb 70", cwd=REPO)
```

```python
# cell 6: check (d). Set PERSIST to the folder that survives between sessions.
PERSIST = "storage"
sh(f"python scripts/molab/heartbeat.py start --hours 4 --gpu --log {os.path.abspath(PERSIST)}/heartbeat.log", cwd=REPO)
```

After cell 6: make sure no cell is running, close the tab, and come back after more than 2 hours. Then run:

```python
# cell 7 (define `sh` and PERSIST again first if the notebook was restarted)
sh(f"python scripts/molab/heartbeat.py status --log {os.path.abspath(PERSIST)}/heartbeat.log", cwd="/tmp/LiDAR_seg_test")
```

If `/tmp/LiDAR_seg_test` no longer exists at that point, the session was reset. That is itself the answer to check (d); the log in the persistent folder still shows the time of the last beat.
