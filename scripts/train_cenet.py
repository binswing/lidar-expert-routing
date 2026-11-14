"""Train the range-image expert (CENet) on expert_train (docs/PLAN.md §5.2).

    python scripts/train_cenet.py --time-stages 300   # timing only: 300 steps at each of the three image widths
    python scripts/train_cenet.py --until-epoch 1     # the first epoch of the full schedule
    python scripts/train_cenet.py                     # carry on to the last epoch

Upstream trains in three stages, each starting from the weights of the one before:
64 x 512 pixels for 100 epochs, 64 x 1024 for 30, 64 x 2048 for 30. Epochs are
counted from 1 to 160 across the stages.

Like scripts/train_spunet.py, the script always continues the run named by --run:
from the local disk, else from the private checkpoint repo, else from scratch. It
uploads the checkpoint after every epoch, continues only a checkpoint of the same
recipe, and does nothing if --until-epoch is already reached. No validation or test
pass runs; a stage starts from the LAST checkpoint of the stage before it.

Needs the data on disk (scripts/restore_data.py --roles expert_train) and a GPU.
Writes results/expert_cenet/<run>.json (or timing.json with --time-stages).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experts import cenet, upstream  # noqa: E402
from protocol import splits  # noqa: E402
from scripts import hf_store  # noqa: E402
from scripts._common import load_dotenv, results_dir, run_masked, write_json  # noqa: E402

CHECKPOINT = "SENet"  # upstream's name for the last checkpoint, inside the stage folder
STATE = "state.json"


def stage_folder(number: int) -> str:
    return f"stage{number}"


def find_state(work: Path, run: str, upload: bool, epochs: tuple[int, ...]) -> dict | None:
    """The state of the run to continue, with the checkpoint it needs on the local disk; None = start from scratch."""
    local = work / run

    def needed(state: dict) -> str | None:
        """The checkpoint the next epoch starts from, relative to the run folder (None before the first epoch)."""
        if state["epoch"] >= sum(epochs):
            return f"{stage_folder(len(epochs))}/{CHECKPOINT}"
        index, done_in_stage = cenet.locate(state["epoch"], epochs)
        if done_in_stage > 0:
            return f"{stage_folder(index + 1)}/{CHECKPOINT}"
        return f"{stage_folder(index)}/{CHECKPOINT}" if index > 0 else None

    if (local / STATE).exists():
        state = json.loads((local / STATE).read_text(encoding="utf-8"))
        checkpoint = needed(state)
        if checkpoint is None or (local / checkpoint).exists():
            print(f"continuing from the local checkpoint in {local}", flush=True)
            return state
    if upload and f"{run}/{STATE}" in set(hf_store.listing("checkpoints")):
        start = time.time()
        state = json.loads(hf_store.download("checkpoints", f"{run}/{STATE}", work).read_text(encoding="utf-8"))
        checkpoint = needed(state)
        if checkpoint is not None:
            hf_store.download("checkpoints", f"{run}/{checkpoint}", work)
        print(f"continuing from the checkpoint in the repo (downloaded in {time.time() - start:.0f} s)", flush=True)
        return state
    return None


def make_trainer(folder: Path, arch: dict, data: dict, data_root: Path, logdir: Path, previous: Path | None,
                 resume: bool, seed: int):
    """Upstream's Trainer for one stage, set up as upstream's train.py does it."""
    from modules.trainer import Trainer

    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "arch_cfg.yaml").write_text(yaml.safe_dump(arch), encoding="utf-8")   # upstream keeps copies too
    (logdir / "data_cfg.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    cenet.seed_everything(seed)
    trainer = Trainer(arch, data, str(data_root / "dataset"), str(logdir), path=str(previous) if previous else None,
                      resume=resume)
    trainer.parser.trainloader.generator.manual_seed(seed)   # the shuffling of this session
    return trainer


class Timed:
    """A data loader that remembers when it handed out each batch."""

    def __init__(self, loader):
        self.loader, self.stamps = loader, []

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            self.stamps.append(time.time())
            yield batch


def time_stages(folder: Path, data_root: Path, steps: int, batch_size: int | None, workers: int | None) -> int:
    """Run `steps` training steps at each stage's image width, from untrained weights; nothing is kept."""
    import torch

    data = cenet.build_data_config(folder)
    report = {"steps_per_stage": steps, "stages": [], "note": "timing only: untrained weights, nothing saved"}
    total_hours = 0.0
    for stage in cenet.STAGES:
        arch = cenet.build_arch_config(folder, stage, epochs=1, batch_size=batch_size, workers=workers)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
            trainer = make_trainer(folder, arch, data, data_root, Path(scratch), None, False, cenet.SEED)
            full = trainer.parser.trainloader
            steps_per_epoch = len(full)
            subset = torch.utils.data.Subset(trainer.parser.train_dataset, range(min(len(full.dataset), steps * full.batch_size)))
            timed = Timed(torch.utils.data.DataLoader(subset, batch_size=full.batch_size, shuffle=True,
                                                      num_workers=full.num_workers, drop_last=True))
            trainer.parser.trainloader = timed
            torch.cuda.reset_peak_memory_stats()
            started = time.time()
            trainer.train()
            seconds = time.time() - started
            half = len(timed.stamps) // 2
            steady = (timed.stamps[-1] - timed.stamps[half]) / max(1, len(timed.stamps) - 1 - half)
            epoch_minutes = steady * steps_per_epoch / 60
            hours = epoch_minutes * stage.epochs / 60
            total_hours += hours
            report["stages"].append({
                "stage": stage.number, "width": stage.width, "epochs": stage.epochs, "steps_timed": len(timed.stamps),
                "seconds": round(seconds, 1), "seconds_per_step_second_half": round(steady, 4),
                "data_wait_share": round(trainer.data_time_t.sum / max(trainer.batch_time_t.sum, 1e-9), 3),
                "steps_per_epoch": steps_per_epoch, "projected_epoch_minutes": round(epoch_minutes, 2),
                "projected_stage_hours": round(hours, 2), "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "batch_size": full.batch_size, "workers": full.num_workers,
            })
            trainer.tb_logger.close()  # so that the temporary folder can be removed
            del trainer, timed, subset
            gc.collect()
            torch.cuda.empty_cache()
    report["projected_total_hours"] = round(total_hours, 2)
    write_json(results_dir("expert_cenet") / "timing.json", report)

    print("\n=== CENet timing (untrained weights; nothing was saved) ===")
    for s in report["stages"]:
        print(f"stage {s['stage']}, 64 x {s['width']}: {s['steps_timed']} steps of {s['batch_size']} scans, "
              f"{s['seconds_per_step_second_half']:.3f} s per step in the second half, waiting for data "
              f"{100 * s['data_wait_share']:.0f}% of the time, peak GPU memory {s['peak_gpu_gib']:.1f} GiB "
              f"-> {s['projected_epoch_minutes']:.1f} min per epoch of {s['steps_per_epoch']} steps, "
              f"{s['projected_stage_hours']:.1f} h for its {s['epochs']} epochs")
    print(f"all three stages: {report['projected_total_hours']:.1f} h (a projection from {steps} steps per stage, "
          "not a measurement)")
    return 0


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, default=Path("/tmp/data"), help="holds dataset/sequences/SS/...")
    parser.add_argument("--work", type=Path, default=Path("/tmp/work"), help="local folder for runs")
    parser.add_argument("--run", default="cenet-v1", help="name of the run, locally and in the checkpoint repo")
    parser.add_argument("--stage-epochs", type=int, nargs=3, metavar="N",
                        help="epochs of the three stages (default: upstream's 100 30 30)")
    parser.add_argument("--batch-size", type=int, help="default: upstream's 6")
    parser.add_argument("--workers", type=int, help="data loader processes (default: upstream's 6)")
    parser.add_argument("--until-epoch", type=int, metavar="N",
                        help="end this session when N epochs are done in total (default: all of them)")
    parser.add_argument("--time-stages", type=int, metavar="STEPS",
                        help="timing only: run STEPS steps at each stage's image width and keep nothing")
    parser.add_argument("--no-upload", action="store_true", help="keep the checkpoints on the local disk only")
    parser.add_argument("--skip-data-check", action="store_true",
                        help="do not require all 15,237 expert_train frames on disk (tests on a few scans only)")
    args = parser.parse_args()
    upload = not args.no_upload and not args.time_stages
    epochs = cenet.stage_epochs(args.stage_epochs)
    total = sum(epochs)

    folder = upstream.use("cenet")
    if not args.skip_data_check:
        frames = splits.check_on_disk(args.data_root / "dataset", cenet.ROLE)
        print(f"data: {frames} {cenet.ROLE} frames on disk, as in the split list", flush=True)
    if args.time_stages:
        return time_stages(folder, args.data_root, args.time_stages, args.batch_size, args.workers)

    spec = cenet.recipe(args.stage_epochs, args.batch_size or 6)
    sha = cenet.recipe_sha(spec)
    not_the_plan = []
    if epochs != cenet.stage_epochs():
        not_the_plan.append(f"stage epochs {list(epochs)} instead of {list(cenet.stage_epochs())}")
    if args.batch_size not in (None, 6):
        not_the_plan.append(f"batch size {args.batch_size} instead of 6")
    if args.skip_data_check:
        not_the_plan.append("the data on disk was not checked against the expert_train list")
    print(f"run {args.run}: stages of {list(epochs)} epochs, batch {args.batch_size or 6}, seed {cenet.SEED}, "
          f"recipe {sha[:12]}" + "".join(f"\n  NOT the plan's recipe: {note}" for note in not_the_plan), flush=True)
    if upload:
        found = hf_store.check("checkpoints", write=True)
        print(f"checkpoint repo: {found['repo']} (private, writable)", flush=True)

    work = args.work / args.run
    work.mkdir(parents=True, exist_ok=True)
    state = find_state(args.work, args.run, upload, epochs)
    if state is not None and state["recipe_sha256"] != sha:
        changed = sorted(k for k in spec if state["recipe"].get(k) != spec[k])
        print(f"STOP: run {args.run} was started with another recipe (different: {changed}). "
              "Continue it with the same settings, or start a new run under another --run name.")
        return 1
    if state is None:
        state = {"run": args.run, "recipe_sha256": sha, "recipe": spec, "epoch": 0, "records": []}
        print("no checkpoint found: starting from scratch", flush=True)
    report_path = results_dir("expert_cenet") / f"{args.run}.json"
    until = min(total, args.until_epoch) if args.until_epoch else total
    if state["epoch"] >= until:
        print(f"run {args.run} has {state['epoch']} of {total} epochs done, which reaches the requested {until}; "
              "nothing to do")
        write_json(report_path, state)
        return 0

    import torch

    data = cenet.build_data_config(folder)
    session_records: list[dict] = []
    pending_upload = {"failed": False}
    started = time.time()

    while state["epoch"] < until:
        index, done_in_stage = cenet.locate(state["epoch"], epochs)
        stage, number = cenet.STAGES[index], index + 1
        arch = cenet.build_arch_config(folder, stage, epochs=epochs[index], batch_size=args.batch_size, workers=args.workers)
        previous = work / stage_folder(number - 1) if number > 1 and done_in_stage == 0 else None
        # seed + epochs already done: a continued session must not replay the shuffling of the first one
        trainer = make_trainer(folder, arch, data, args.data_root, work / stage_folder(number), previous,
                               resume=done_in_stage > 0, seed=cenet.SEED + state["epoch"])
        trainer.stop_epoch = min(epochs[index], done_in_stage + until - state["epoch"])
        print(f"stage {number} of 3 (64 x {stage.width}): epochs {done_in_stage + 1} to {trainer.stop_epoch} of "
              f"{epochs[index]} in this stage, {trainer.parser.get_train_size()} steps per epoch", flush=True)
        marks = {"time": time.time(), "data": trainer.data_time_t.sum}
        torch.cuda.reset_peak_memory_stats()

        def after_epoch(epoch_in_stage: int, trainer=trainer, number=number, stage=stage, marks=marks) -> None:
            now = time.time()
            record = {
                "epoch": state["epoch"] + 1, "stage": number, "epoch_in_stage": epoch_in_stage + 1,
                "width": stage.width, "seconds": round(now - marks["time"], 1),
                "iterations": trainer.parser.get_train_size(),
                "data_wait_seconds": round(trainer.data_time_t.sum - marks["data"], 1),
                "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                "train_loss": round(float(trainer.info["train_loss"]), 4),
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            }
            state["epoch"] = record["epoch"]
            state["records"].append(record)
            session_records.append(record)
            write_json(work / STATE, state)
            line = (f"epoch {record['epoch']}/{total} done (stage {number}, epoch {record['epoch_in_stage']}/"
                    f"{epochs[number - 1]}): {record['seconds'] / 60:.1f} min, waited for data "
                    f"{record['data_wait_seconds'] / 60:.1f} min, peak GPU memory {record['peak_gpu_gib']:.1f} GiB, "
                    f"train loss {record['train_loss']:.3f}")
            if upload:
                try:
                    t0 = time.time()
                    hf_store.upload("checkpoints", {
                        f"{args.run}/{stage_folder(number)}/{CHECKPOINT}": work / stage_folder(number) / CHECKPOINT,
                        f"{args.run}/{STATE}": work / STATE})
                    hf_store.squash("checkpoints")
                    record["upload_seconds"] = round(time.time() - t0, 1)
                    pending_upload["failed"] = False
                    write_json(work / STATE, state)
                    line += f", checkpoint uploaded in {record['upload_seconds']:.0f} s"
                except Exception as err:  # noqa: BLE001 - training goes on; the next epoch uploads again
                    pending_upload["failed"] = True
                    line += f", UPLOAD FAILED ({type(err).__name__}); the checkpoint is on the local disk only"
            print(line, flush=True)
            marks["time"], marks["data"] = time.time(), trainer.data_time_t.sum
            torch.cuda.reset_peak_memory_stats()

        trainer.after_epoch = after_epoch
        trainer.train()
        trainer.tb_logger.close()
        del trainer
        gc.collect()
        torch.cuda.empty_cache()

    result = {"epochs_done": state["epoch"], "epochs_total": total, "epochs_this_session": len(session_records)}
    if session_records:
        by_stage = {}
        for record in session_records:
            by_stage.setdefault(record["stage"], []).append(record["seconds"] + record.get("upload_seconds", 0.0))
        result["median_epoch_seconds_by_stage_this_session"] = {k: round(statistics.median(v), 1) for k, v in by_stage.items()}
    write_json(report_path, {**state, "summary": result, "not_the_plan": not_the_plan,
                             "session_seconds": round(time.time() - started, 1), "uploaded": upload})
    print("\n=== CENet training report ===")
    print(f"epochs done: {result['epochs_done']} of {total} ({result['epochs_this_session']} in this session, "
          f"{(time.time() - started) / 60:.1f} min)")
    for number, seconds in result.get("median_epoch_seconds_by_stage_this_session", {}).items():
        print(f"stage {number}: median epoch in this session {seconds / 60:.1f} min (upload included)")
    if not_the_plan:
        print("NOT the plan's recipe: " + "; ".join(not_the_plan))
    return 1 if pending_upload["failed"] else 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    sys.exit(run_masked(main))
