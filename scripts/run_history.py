"""Show every finished epoch of a training run, from the run's saved state (docs/PLAN.md §3).

    python scripts/run_history.py --run cenet-v1

The training scripts add one record per finished epoch to state.json and upload it
with every checkpoint. That file, not the job's log, is the record of a run: a log
can be lost when a molab session ends, the state cannot. This prints the history and
checks it from both sides: the local disk (what a job in this session has written)
and the private checkpoint repo (what the next session will continue from).

If the two disagree, the script says from which epoch on and ends with exit code 1.
That would mean a second copy of the run is training somewhere else and uploading to
the same place.

Changes nothing: the repo's copy goes to a temporary folder. Needs no GPU.
"""
from __future__ import annotations

import argparse
import datetime
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import hf_store  # noqa: E402
from scripts._common import run_masked  # noqa: E402

STATE = "state.json"
SAME_EPOCH = ("epoch", "finished_utc", "seconds")  # equal in two histories only if one process trained the epoch
BREAK_SECONDS = 60.0  # a longer pause between two epochs is reported as a restart


def read_local(work: Path, run: str) -> dict | None:
    path = work / run / STATE
    for attempt in range(5):  # a running job rewrites this file after every epoch
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if attempt == 4:
                raise
            time.sleep(0.3)


def read_repo(run: str) -> dict | None:
    if f"{run}/{STATE}" not in set(hf_store.listing("checkpoints")):
        return None
    with tempfile.TemporaryDirectory() as folder:  # never into the work folder: a running job owns the file there
        return json.loads(hf_store.download("checkpoints", f"{run}/{STATE}", Path(folder)).read_text(encoding="utf-8"))


def first_difference(a: list[dict], b: list[dict]) -> int | None:
    """The epoch at which two histories part, looking at the epochs both have; None if they do not."""
    for x, y in zip(a, b):
        if any(x.get(key) != y.get(key) for key in SAME_EPOCH):
            return x.get("epoch")
    return None


def total_epochs(state: dict) -> int | None:
    recipe = state.get("recipe", {})
    if "stage_epochs" in recipe:
        return sum(recipe["stage_epochs"])
    return recipe.get("epochs")


def finished(record: dict) -> datetime.datetime | None:
    return datetime.datetime.fromisoformat(record["finished_utc"]) if record.get("finished_utc") else None


def pause_before(previous: dict, record: dict) -> float | None:
    """Seconds between the end of one epoch (and its upload) and the start of the next."""
    if finished(previous) is None or finished(record) is None:
        return None
    return ((finished(record) - finished(previous)).total_seconds() - record["seconds"]
            - previous.get("upload_seconds", 0.0))


def epoch_line(record: dict) -> str:
    parts = [f"epoch {record['epoch']:>3}"]
    if "stage" in record:
        parts.append(f"stage {record['stage']} (64 x {record['width']}), {record['epoch_in_stage']:>3} in stage")
    parts.append(f"{record['seconds'] / 60:5.1f} min")
    if "data_wait_seconds" in record:
        parts.append(f"data wait {record['data_wait_seconds'] / 60:.1f} min")
    if "peak_gpu_gib" in record:
        parts.append(f"{record['peak_gpu_gib']:.1f} GiB")
    if "train_loss" in record:
        parts.append(f"train loss {record['train_loss']:.3f}")
    if "upload_seconds" in record:
        parts.append(f"upload {record['upload_seconds']:.0f} s")
    if finished(record) is not None:
        parts.append(f"finished {finished(record):%Y-%m-%d %H:%M:%S} UTC")
    return " | ".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="the run's name, e.g. cenet-v1 or spunet-v1")
    parser.add_argument("--work", type=Path, default=Path("/tmp/work"), help="holds <run>/state.json of this session")
    parser.add_argument("--no-repo", action="store_true", help="look at the local disk only")
    args = parser.parse_args()

    local = read_local(args.work, args.run)
    repo = None if args.no_repo else read_repo(args.run)
    if local is None and repo is None:
        print(f"run {args.run}: no state on the local disk ({args.work / args.run})"
              + ("" if args.no_repo else " or in the checkpoint repo") + ". Nothing has been trained under this name.")
        return 1

    local_records = local["records"] if local else []
    repo_records = repo["records"] if repo else []
    state, records = (local, local_records) if len(local_records) >= len(repo_records) else (repo, repo_records)
    total = total_epochs(state)
    print(f"=== run {args.run}: {len(records)} epochs done" + (f" of {total}" if total else "")
          + f" (recipe {state['recipe_sha256'][:12]}) ===")
    for previous, record in zip([None, *records], records):
        pause = pause_before(previous, record) if previous else None
        if pause is not None and pause > BREAK_SECONDS:
            print(f"  -- {pause / 60:.0f} min without training between epochs {previous['epoch']} and "
                  f"{record['epoch']}: a restart or a new session --")
        print(epoch_line(record))

    by_stage: dict = {}
    for record in records:
        by_stage.setdefault(record.get("stage"), []).append(record["seconds"] + record.get("upload_seconds", 0.0))
    for stage, seconds in by_stage.items():
        print(("all epochs" if stage is None else f"stage {stage}") + f": {len(seconds)} epochs, "
              f"median {statistics.median(seconds) / 60:.1f} min per epoch with its upload, {sum(seconds) / 3600:.1f} h in all")

    if args.no_repo:
        return 0
    if local is None:
        print(f"checkpoint repo: holds these {len(repo_records)} epochs. No state on the local disk: "
              "no job of this run has trained in this session.")
        return 0
    if repo is None:
        print("checkpoint repo: has NO state for this run; the history above is on the local disk only.")
        return 0
    parted = first_difference(local_records, repo_records)
    if parted is not None:
        print(f"WARNING: the local disk and the checkpoint repo disagree from epoch {parted} on. "
              "A second copy of this run is, or was, training somewhere else and uploading to the same place.")
        return 1
    behind = len(local_records) - len(repo_records)
    if behind == 0:
        print(f"checkpoint repo: holds the same {len(repo_records)} epochs as the local disk.")
        return 0
    if behind > 0:
        print(f"checkpoint repo: {behind} epoch(s) behind the local disk (it holds {len(repo_records)}). "
              "An upload is under way, or the last one failed; the job uploads again after the next epoch.")
        return 0
    print(f"WARNING: the checkpoint repo is {-behind} epoch(s) ahead of the local disk. "
          "Something other than this session's job is uploading to this run.")
    return 1


if __name__ == "__main__":
    sys.exit(run_masked(main))
