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

Paste each block into its own cell. `tests/test_molab_cells.py` runs these exact cells through marimo, so copy them unchanged.

```python
# cell 1: setup. Runs once per session. The repo is private, so this needs a GitHub
# token stored as the molab secret GITHUB_TOKEN (see "GitHub token" below).
import hashlib, os, shlex, subprocess, sys, urllib.request, urllib.error

TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
REPO = "/tmp/LiDAR_seg_test"
PY = shlex.quote(sys.executable)                    # the notebook's own Python, so the scripts see its packages
PERSIST = shlex.quote(os.path.abspath("storage"))   # the folder that survives between sessions

def hide(text):  # the token is never printed
    return text.replace(TOKEN, "***") if TOKEN else text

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
# cell 3: all day-1 checks in one go, about 10 minutes. Send back everything it prints.
sh(f"{PY} scripts/molab/day1.py --persist {PERSIST}", cwd=REPO)
```

```python
# cell 4: check (d). Run it again after more than 2 hours.
sh(f"{PY} scripts/molab/heartbeat.py status --log {PERSIST}/heartbeat.log", cwd=REPO)
```

After cell 3 has finished: make sure no cell is running, close the tab, come back after more than 2 hours and run cell 4.

### How marimo runs these cells

- marimo re-runs cells on its own. Running cell 1 also runs every cell that uses `sh`, so cells 2, 3 and 4 follow by themselves. A notebook that restarts may run everything again. Both are fine: repeating a check does no harm, and the heartbeat never starts twice (if its log already holds a run, cell 3 only prints that run's status).
- A name can be defined in only one cell. Do not copy `sh`, or any `import` line, into another cell.
- To run a single step again, change cell 3 for one run, for example `... day1.py --persist {PERSIST} --only check`. The steps are `probe`, `install`, `check`, `disk` and `heartbeat`.
- If `/tmp/LiDAR_seg_test` is gone when you come back, the session was reset. Cell 1 clones the repo again, and the log in the persistent folder still shows the time of the last beat. That is itself the answer to check (d).

### Sending the results back

Either way works:

- Download the notebook as a Jupyter notebook (`.ipynb`) and save it in `scripts/molab/result/`. That file keeps what the cells printed. The Markdown download does not: it holds only the code.
- Or copy everything cell 3 printed, from the first `#####` line to the end, and paste it into the chat. Do the same for cell 4 later.

`scripts/molab/result/` is git-ignored. The report of cell 3 is also saved on molab as `/tmp/LiDAR_seg_test/results/day1/day1_report.txt`.

### GitHub token

The three lines printed before the clone tell you what is wrong if it fails:

| Printed | Meaning | Fix |
| --- | --- | --- |
| starts with `(empty)` | molab does not expose the secret | add the secret named exactly `GITHUB_TOKEN`, then restart the notebook |
| accepts the token: 401 | GitHub does not know this value | it is not a token (a password does not work), or it was mistyped, expired or revoked: create a new one |
| 401 again, and the fingerprint is the same as before you changed the secret | the notebook still holds the old value | restart the notebook so it reloads its secrets |
| can read the repo: 404 | the token is valid but has no access to this repo | recreate it with the settings below |

To create the token: GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. Resource owner `binswing`; Repository access "Only select repositories" → `LiDAR_seg_test`; Repository permissions → Contents: Read-only. Copy the value (it starts with `github_pat_`) into the molab secret. It is shown only once.
