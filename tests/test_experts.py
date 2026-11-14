"""The expert patches and pins, checked without torch or the upstream code (docs/PLAN.md §5, experts/README.md)."""
from __future__ import annotations

import re

from experts import spunet, upstream
from protocol import splits
from scripts import hf_store


def test_pins_are_full_commit_ids_and_the_patch_files_exist():
    for name, spec in upstream.UPSTREAM.items():
        assert re.fullmatch(r"[0-9a-f]{40}", spec["commit"]), name
        assert spec["patch"].is_file() and spec["url"].startswith("https://github.com/"), name
        assert re.fullmatch(r"[0-9a-f]{64}", upstream.patch_sha(name))


def test_the_pointcept_patch_replaces_the_upstream_splits_by_the_protocol_roles():
    patch = upstream.UPSTREAM["pointcept"]["patch"].read_text(encoding="utf-8")
    added = re.findall(r"^\+\s+(\w+)=\[([\d, ]+)\],$", patch, flags=re.M)
    removed = re.findall(r"^-\s+(\w+)=\[([\d, ]+)\],$", patch, flags=re.M)
    as_dict = lambda rows: {name: tuple(int(n) for n in numbers.split(",")) for name, numbers in rows}  # noqa: E731

    # both dataset classes of the file get the same four roles, equal to data/splits/semantickitti.yaml
    assert len(added) == 2 * len(splits.ROLES)
    assert as_dict(added) == {role: splits.sequences(role) for role in splits.ROLES}
    # and upstream's own split names are gone, so nothing can ask for "train" or "val" by accident
    assert set(as_dict(removed)) == {"train", "val", "test"}
    assert as_dict(removed)["train"] == (0, 1, 2, 3, 4, 5, 6, 7, 9, 10) and as_dict(removed)["val"] == (8,)


def test_the_recipe_fingerprint_changes_with_anything_that_changes_the_run():
    base = spunet.recipe()
    assert base["role"] == "expert_train" and base["epochs"] == 50 and base["batch_size"] == 12 and base["seed"] == 0
    assert base["upstream_commit"] == upstream.UPSTREAM["pointcept"]["commit"]
    shas = {spunet.recipe_sha(spec) for spec in (base, spunet.recipe(epochs=49), spunet.recipe(batch_size=6),
                                                 spunet.recipe(seed=1), {**base, "patch_sha256": "0" * 64},
                                                 {**base, "clip_box": list(spunet.UPSTREAM_CLIP_BOX)})}
    assert len(shas) == 6 and spunet.recipe_sha(spunet.recipe()) == spunet.recipe_sha(base)


def test_squash_keeps_going_when_the_hub_refuses(monkeypatch, capsys):
    calls = []

    class Client:
        def __init__(self, fail):
            self.fail = fail

        def super_squash_history(self, repo_id, *, repo_type, commit_message):
            calls.append((repo_id, repo_type))
            if self.fail:
                raise ConnectionError("network")

    monkeypatch.setattr(hf_store.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(hf_store, "api", lambda: Client(fail=False))
    assert hf_store.squash("checkpoints") is True and calls == [hf_store.repo("checkpoints")]
    monkeypatch.setattr(hf_store, "api", lambda: Client(fail=True))
    assert hf_store.squash("checkpoints") is False            # training must not stop because of this
    assert "could not squash" in capsys.readouterr().out


def test_the_cenet_patch_removes_validation_based_choices_and_old_names():
    patch = upstream.UPSTREAM["cenet"]["patch"].read_text(encoding="utf-8")
    removed = [line[1:] for line in patch.splitlines() if line.startswith("-") and not line.startswith("---")]
    added = [line[1:] for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++")]
    assert sorted(set(re.findall(r"^diff --git a/(\S+)", patch, flags=re.M))) == [
        "common/laserscan.py", "dataset/kitti/parser.py", "modules/losses/boundary_loss.py", "modules/trainer.py"]

    # a later stage no longer starts from the checkpoint that upstream chose on sequence 08
    assert any('"/SENet_valid_best"' in line for line in removed)
    assert not any("SENet_valid_best" in line and "torch.load" in line for line in added)
    assert sum("weights_only=False" in line for line in added) == 2
    # validation is tied to configured validation sequences, of which the experts have none
    assert any("if self.valid_sequences:" in line for line in added)
    assert any("validation = self.parser.get_valid_set() is not None" in line for line in added)
    # NumPy >= 1.24 has no np.float
    assert sum("dtype=np.float)" in line for line in removed) == 2
    assert sum("dtype=np.float32)" in line for line in added) == 2


def test_the_cenet_recipe_fingerprint():
    from experts import cenet

    base = cenet.recipe()
    assert base["stage_epochs"] == [100, 30, 30] and base["batch_size"] == 6 and base["seed"] == 1024
    assert base["role"] == "expert_train" and base["upstream_commit"] == upstream.UPSTREAM["cenet"]["commit"]
    shas = {cenet.recipe_sha(spec) for spec in (base, cenet.recipe((100, 30, 29)), cenet.recipe(batch_size=4),
                                                {**base, "patch_sha256": "0" * 64})}
    assert len(shas) == 4
