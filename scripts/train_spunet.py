"""Train the voxel expert (SpUNet) on expert_train (docs/PLAN.md §5.1).

    python scripts/train_spunet.py --until-epoch 1   # the first epoch of the full schedule: the timing run
    python scripts/train_spunet.py --until-epoch 25  # carry on until 25 epochs are done
    python scripts/train_spunet.py                   # carry on to the last epoch

The script always continues the run named by --run: it looks for that run's last
checkpoint on the local disk, then in the private checkpoint repo, and starts from
scratch only if there is none. So after a session ends (molab stops after 12 h), the
same command carries on, and a command whose --until-epoch is already reached does
nothing. A checkpoint is only continued by the same recipe (epochs,
batch size, seed, patch, class weights); otherwise the script stops and says so.

After every epoch the checkpoint (model, optimizer, schedule, epoch number) and
state.json (the recipe and the time of every epoch) are uploaded in one commit.
No validation or test pass runs, and the model of the last epoch is the result.

Needs the data on disk (scripts/restore_data.py --roles expert_train) and a GPU.
Writes results/expert_spunet/<run>.json.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experts import spunet, upstream  # noqa: E402
from protocol import splits  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import load_dotenv, results_dir, run_masked, write_json  # noqa: E402

CHECKPOINT = "model/model_last.pth"  # where Pointcept's CheckpointSaver writes, relative to the run folder
STATE = "state.json"


def find_state(work: Path, run: str, upload: bool) -> dict | None:
    """The state of the run to continue: from the local disk, else from the checkpoint repo, else None."""
    local = work / run
    if (local / STATE).exists() and (local / CHECKPOINT).exists():
        print(f"continuing from the local checkpoint in {local}", flush=True)
        return json.loads((local / STATE).read_text(encoding="utf-8"))
    if upload and {f"{run}/{STATE}", f"{run}/{CHECKPOINT}"} <= set(hf_store.listing("checkpoints")):
        start = time.time()
        hf_store.download("checkpoints", f"{run}/{CHECKPOINT}", work)
        state_path = hf_store.download("checkpoints", f"{run}/{STATE}", work)
        print(f"continuing from the checkpoint in the repo (downloaded in {time.time() - start:.0f} s)", flush=True)
        return json.loads(state_path.read_text(encoding="utf-8"))
    return None


def quiet_console(log_file: Path, resume: bool) -> None:
    """Pointcept logs its config and every iteration. Keep that in train.log; the console gets short lines.

    The logger is created here exactly as the trainer would create it; the trainer then reuses it.
    """
    from pointcept.utils.logger import get_root_logger

    logger = get_root_logger(log_file=str(log_file), file_mode="a" if resume else "w")
    for handler in logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            handler.setLevel(logging.WARNING)


def summary(state: dict, epochs: int, session_records: list[dict]) -> dict:
    """What was measured, and a projection for the rest of the schedule."""
    out = {"epochs_done": state["epoch"], "epochs_total": epochs, "epochs_this_session": len(session_records)}
    if session_records:
        seconds = [r["seconds"] + r.get("upload_seconds", 0.0) for r in session_records]
        median = statistics.median(seconds)
        out.update({
            "median_epoch_seconds_this_session": round(median, 1),
            "data_wait_share_this_session": round(sum(r["data_wait_seconds"] for r in session_records)
                                                  / sum(r["seconds"] for r in session_records), 3),
            "peak_gpu_gib_this_session": max(r["peak_gpu_gib"] for r in session_records),
            "projected_hours_for_all_epochs": round(median * epochs / 3600, 2),
            "projected_hours_remaining": round(median * (epochs - state["epoch"]) / 3600, 2),
        })
    return out


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--work", type=Path, default=Path("/tmp/work"), help="local folder for runs")
    parser.add_argument("--run", default="spunet-v1", help="name of the run, locally and in the checkpoint repo")
    parser.add_argument("--epochs", type=int, default=spunet.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=spunet.BATCH_SIZE)
    parser.add_argument("--seed", type=int, default=spunet.SEED)
    parser.add_argument("--workers", type=int, default=16, help="data loader processes (upstream: 16)")
    parser.add_argument("--until-epoch", type=int, metavar="N",
                        help="end this session when N epochs are done in total (default: all of them)")
    parser.add_argument("--print-every", type=int, default=100, help="iterations between progress lines")
    parser.add_argument("--no-upload", action="store_true", help="keep the checkpoints on the local disk only")
    parser.add_argument("--skip-data-check", action="store_true",
                        help="do not require all 15,237 expert_train frames on disk (tests on a few scans only)")
    args = parser.parse_args()
    upload = not args.no_upload

    spec = spunet.recipe(args.epochs, args.batch_size, args.seed)
    sha = spunet.recipe_sha(spec)
    not_the_plan = [f"{name} {got} instead of {plan}" for name, got, plan in (
        ("epochs", args.epochs, spunet.EPOCHS), ("batch size", args.batch_size, spunet.BATCH_SIZE),
        ("seed", args.seed, spunet.SEED)) if got != plan]
    if args.skip_data_check:
        not_the_plan.append("the data on disk was not checked against the expert_train list")
    print(f"run {args.run}: {args.epochs} epochs, batch {args.batch_size}, seed {args.seed}, recipe {sha[:12]}"
          + ("".join(f"\n  NOT the plan's recipe: {note}" for note in not_the_plan)), flush=True)

    folder = upstream.use("pointcept")
    if not args.skip_data_check:
        frames = splits.check_on_disk(args.data_root / "dataset", spunet.ROLE)
        print(f"data: {frames} {spunet.ROLE} frames on disk, as in the split list", flush=True)
    if upload:
        found = hf_store.check("checkpoints", write=True)
        print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)

    work = args.work / args.run
    (work / "model").mkdir(parents=True, exist_ok=True)
    state = find_state(args.work, args.run, upload)
    if state is not None and state["recipe_sha256"] != sha:
        changed = sorted(k for k in spec if state["recipe"].get(k) != spec[k])
        print(f"STOP: run {args.run} was started with another recipe (different: {changed}). "
              "Continue it with the same settings, or start a new run under another --run name.")
        return 1
    if state is None:
        state = {"run": args.run, "recipe_sha256": sha, "recipe": spec, "epoch": 0, "records": []}
        print("no checkpoint found: starting from scratch", flush=True)
    done_before = state["epoch"]
    report_path = results_dir("expert_spunet") / f"{args.run}.json"
    until = min(args.epochs, args.until_epoch) if args.until_epoch else args.epochs
    if done_before >= until:
        print(f"run {args.run} has {done_before} of {args.epochs} epochs done, which reaches the requested "
              f"{until}; nothing to do")
        write_json(report_path, {**state, "summary": summary(state, args.epochs, [])})
        return 0

    cfg = spunet.build_config(folder, args.data_root, work, epochs=args.epochs, batch_size=args.batch_size,
                              seed=args.seed + done_before, num_worker=args.workers,
                              weight=work / CHECKPOINT if done_before else None, resume=bool(done_before))
    # seed + epochs already done: a continued session must not replay the shuffling of the first one
    if not done_before:
        cfg.dump(str(work / "config.py"))

    session_records: list[dict] = []
    pending_upload = {"failed": False}

    def push() -> float:
        start = time.time()
        hf_store.upload("checkpoints", {f"{args.run}/{CHECKPOINT}": work / CHECKPOINT,
                                        f"{args.run}/{STATE}": work / STATE})
        hf_store.squash("checkpoints")  # older checkpoints are of no use and would fill the storage quota
        return time.time() - start

    def after_epoch(record: dict) -> None:
        state["epoch"] = record["epoch"]
        state["records"].append(record)
        session_records.append(record)
        write_json(work / STATE, state)
        line = (f"epoch {record['epoch']}/{args.epochs} done: {record['seconds'] / 60:.1f} min, "
                f"{record['iterations']} iterations, waited for data {record['data_wait_seconds'] / 60:.1f} min, "
                f"peak GPU memory {record['peak_gpu_gib']:.1f} GiB")
        if upload:
            try:
                record["upload_seconds"] = round(push(), 1)
                pending_upload["failed"] = False
                write_json(work / STATE, state)
                line += f", checkpoint uploaded in {record['upload_seconds']:.0f} s"
            except Exception as err:  # noqa: BLE001 - training goes on; the next epoch uploads again
                pending_upload["failed"] = True
                line += f", UPLOAD FAILED ({type(err).__name__}); the checkpoint is on the local disk only"
        print(line, flush=True)

    spunet.register_session_hook()
    spunet.SESSION.update(stop_after=until - done_before, after_epoch=after_epoch, print_every=args.print_every,
                          epochs=args.epochs)

    from pointcept.engines.defaults import default_setup
    from pointcept.engines.train import TRAINERS

    cfg = default_setup(cfg)
    quiet_console(work / "train.log", resume=bool(done_before))
    trainer = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
    print(f"training: epochs {done_before + 1} to {until} of {args.epochs}, "
          f"{len(trainer.train_loader)} iterations per epoch, {args.workers} data workers; "
          f"every iteration is logged in {work / 'train.log'}", flush=True)
    started = time.time()
    trainer.train()

    if upload and pending_upload["failed"]:
        try:
            push()
            pending_upload["failed"] = False
            print("the last checkpoint is uploaded now", flush=True)
        except Exception as err:  # noqa: BLE001
            print(f"UPLOAD FAILED again ({type(err).__name__}): the last checkpoint is only in {work}", flush=True)

    result = summary(state, args.epochs, session_records)
    write_json(report_path, {**state, "summary": result, "not_the_plan": not_the_plan,
                             "session_seconds": round(time.time() - started, 1), "uploaded": upload})
    print("\n=== SpUNet training report ===")
    print(f"epochs done: {result['epochs_done']} of {result['epochs_total']} "
          f"({result['epochs_this_session']} in this session, {(time.time() - started) / 60:.1f} min)")
    if session_records:
        print(f"median epoch in this session: {result['median_epoch_seconds_this_session'] / 60:.1f} min "
              f"(upload included); waiting for data: {100 * result['data_wait_share_this_session']:.0f}% of the "
              f"training time; peak GPU memory {result['peak_gpu_gib_this_session']:.1f} GiB")
        print(f"at this rate all {args.epochs} epochs take {result['projected_hours_for_all_epochs']:.1f} h and the "
              f"rest takes {result['projected_hours_remaining']:.1f} h (a projection from this session, not a measurement)")
    if not_the_plan:
        print("NOT the plan's recipe: " + "; ".join(not_the_plan))
    return 1 if pending_upload["failed"] else 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(run_masked(main))
