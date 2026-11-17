"""A small made-up world on disk for the tests of the training scripts: scans, labels, both experts' outputs,
the fitted files, and a stand-in for the checkpoint repo. No real data.

Imported as `import fusion_world`, like tests/synthetic_scans.py.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import torch

import synthetic_scans as synthetic
from eval import metrics
from protocol import class_weights, compact, dumps, splits
from router import data, features
from scripts import _common, hf_store

C = 19
SOURCE = {"spunet": {"untrained": False, "checkpoint_sha256": "ab" * 32, "epoch": 50},
          "cenet": {"untrained": False, "checkpoint_sha256": "cd" * 32, "epoch": 160}}
T = {"spunet": 2.0, "cenet": 1.5}


def build(tmp_path, monkeypatch, expert_output, frames_per_role: int = 3):
    """Write the world under `tmp_path`.

    `expert_output(expert, target, xyz, rng)` returns one frame's (logits (N, 19), extras {name: (N,) bool})
    for that expert. Returns ({role: frame names}, uploads, the scripts' common arguments). Uploads are
    only recorded; `fake_repo` adds a repo that keeps them.
    """
    monkeypatch.setattr(_common, "RESULTS", tmp_path / "results")
    names = {role: dumps.sample_frames(role, frames_per_role) for role in ("router_train", "router_dev")}
    by_sequence: dict[int, list[int]] = {}
    for name in itertools.chain(*names.values()):
        sequence, frame = splits.parse_frame_id(name)
        by_sequence.setdefault(sequence, []).append(frame)
    synthetic.write_tree(tmp_path / "data", by_sequence)
    rng = np.random.default_rng(0)
    for expert in dumps.EXPERTS:
        assert dumps.claim(tmp_path / "dumps", expert, SOURCE[expert]) is None
        for sequence, frames in by_sequence.items():
            for frame in frames:
                scan = dumps.scan_path(tmp_path / "data", sequence, frame)
                raw = np.fromfile(str(scan).replace("velodyne", "labels").replace(".bin", ".label"), dtype="<u4")
                target = metrics.train_ids(compact.map_labels(raw)).astype(np.int64)
                xyz = np.fromfile(scan, dtype="<f4").reshape(-1, 4)[:, :3]
                logits, extras = expert_output(expert, target, xyz, rng)
                dumps.write_frame(tmp_path / "dumps", expert, sequence, frame,
                                  logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)), extras=extras)
    # the fitted files, as scripts/fit_temperatures.py and fit_feature_stats.py write them
    temperatures = tmp_path / "temperatures.json"
    temperatures.write_text(json.dumps({"sample_only": True, "experts": {
        e: {"temperature": T[e], "source": SOURCE[e]} for e in dumps.EXPERTS}}))
    inputs, log_q = features.Statistics(), features.Statistics(size=38)
    for name in names["router_train"]:
        frame = data.load_frame(tmp_path / "dumps", tmp_path / "data", *splits.parse_frame_id(name))
        tempered = features.tempered([torch.from_numpy(x) for x in frame.logps], [T["spunet"], T["cenet"]])
        inputs.add(features.compute(tempered, torch.from_numpy(frame.xyz), torch.from_numpy(frame.intensity),
                                    torch.from_numpy(frame.lost_pixel)))
        log_q.add(features.log_q_table(tempered))
    stats = tmp_path / "feature_stats.json"
    stats.write_text(json.dumps({"sample_only": True, "features": list(features.NAMES), **inputs.result(),
                                 "log_q": log_q.result(), "temperatures": T, "sources": SOURCE}))
    uploads = []
    monkeypatch.setattr(hf_store, "check", lambda kind, write=True: {"repo": "someone/fake", "private": True})
    monkeypatch.setattr(hf_store, "upload", lambda kind, sent: uploads.append((kind, sorted(sent))))
    monkeypatch.setattr(class_weights, "log_weights", lambda role: [1.0] * C)   # the real weights are 0 for no class here
    common = ("--dumps", tmp_path / "dumps", "--data-root", tmp_path / "data", "--temperatures", temperatures,
              "--feature-stats", stats, "--workers", 2, "--epochs", 30, "--frames-per-step", 2, "--learning-rate", 0.01)
    return names, uploads, common


def make_real(tmp_path, monkeypatch, names, common):
    """The same world seen as a real run: the fitted files not marked as samples, and each split holding exactly
    these frames. Returns the common arguments with the unmarked files."""
    real = {path: tmp_path / f"real_{path.name}" for path in (tmp_path / "temperatures.json", tmp_path / "feature_stats.json")}
    for source, target in real.items():
        target.write_text(json.dumps({**json.loads(source.read_text()), "sample_only": False}))
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names[role]))
    return tuple(real.get(value, value) for value in common)


def fake_repo(tmp_path, monkeypatch, uploads):
    """A folder that stands in for the checkpoint repo: uploads land in it, listing and download read it."""
    repo = tmp_path / "repo"

    def upload(kind, sent):
        uploads.append((kind, sorted(sent)))
        for name, path in sent.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_bytes(path.read_bytes())

    def download(kind, name, local_dir):
        target = local_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((repo / name).read_bytes())
        return target

    monkeypatch.setattr(hf_store, "upload", upload)
    monkeypatch.setattr(hf_store, "download", download)
    monkeypatch.setattr(hf_store, "listing", lambda kind: sorted(p.relative_to(repo).as_posix() for p in repo.rglob("*")
                                                                 if p.is_file()))
    return repo
