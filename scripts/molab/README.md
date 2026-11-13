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
# stored as the molab secret GITHUB_TOKEN (see "GitHub token" below).
import hashlib, os, subprocess, urllib.request, urllib.error

TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()

def sh(cmd, cwd=None):
    out = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    text = f"$ {cmd}\n{out.stdout}{out.stderr}"
    print(text.replace(TOKEN, "***") if TOKEN else text)  # the token is never printed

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

REPO = "/tmp/LiDAR_seg_test"
if not os.path.isdir(REPO):
    sh(f"git clone https://x-access-token:{TOKEN}@github.com/binswing/LiDAR_seg_test.git {REPO}")
else:
    sh("git pull", cwd=REPO)
```

### GitHub token

The three lines printed before the clone tell you what is wrong if it fails:

| Printed | Meaning | Fix |
| --- | --- | --- |
| starts with `(empty)` | molab does not expose the secret | add the secret named exactly `GITHUB_TOKEN`, then restart the notebook |
| accepts the token: 401 | GitHub does not know this value | it is not a token (a password does not work), or it was mistyped, expired or revoked: create a new one |
| 401 again, and the fingerprint is the same as before you changed the secret | the notebook still holds the old value | restart the notebook so it reloads its secrets |
| can read the repo: 404 | the token is valid but has no access to this repo | recreate it with the settings below |

To create the token: GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token. Resource owner `binswing`; Repository access "Only select repositories" → `LiDAR_seg_test`; Repository permissions → Contents: Read-only. Copy the value (it starts with `github_pat_`) into the molab secret. It is shown only once.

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
