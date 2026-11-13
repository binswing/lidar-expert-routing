"""Access to the project's private Hugging Face repos (docs/PLAN.md §3, configs/storage.yaml).

    python scripts/hf_store.py check     # can the token see and write the three repos, and are they private?

The token is read from the HF_TOKEN environment variable (a molab secret). It is
never printed. Uploads are refused if the target repo is public, because the data
must not be redistributed.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts._common import REPO, run_masked  # noqa: E402

KINDS = ("data", "outputs", "checkpoints")


class StoreError(RuntimeError):
    """The Hugging Face repo cannot be used as required."""


def repo(kind: str) -> tuple[str, str]:
    """(repo id, repo type) of one of the three repos."""
    entry = yaml.safe_load((REPO / "configs" / "storage.yaml").read_text(encoding="utf-8"))["repos"][kind]
    return entry["id"], entry["type"]


def api():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # progress bars would flood the notebook output
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise StoreError("HF_TOKEN is not set. On molab, add it as a secret and restart the notebook.")
    return HfApi(token=token)


def retried(call, what: str, attempts: int = 4):
    """Run `call`; on a network error wait and try again."""
    from huggingface_hub.errors import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError

    for attempt in range(1, attempts + 1):
        try:
            return call()
        except (RepositoryNotFoundError, GatedRepoError, EntryNotFoundError, StoreError):
            raise  # trying again does not help
        except Exception as err:  # noqa: BLE001 - network errors come in many types
            if attempt == attempts:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f"  {what} failed ({type(err).__name__}); attempt {attempt + 1} of {attempts} in {wait} s", flush=True)
            time.sleep(wait)


def check(kind: str, write: bool = True) -> dict:
    """Make sure the repo exists, is private and (if `write`) writable. Returns what was found."""
    from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError

    repo_id, repo_type = repo(kind)
    client = api()
    try:
        info = retried(lambda: client.repo_info(repo_id, repo_type=repo_type), f"reading {repo_id}")
    except RepositoryNotFoundError:
        raise StoreError(f"{repo_type} repo {repo_id} does not exist, or the token cannot see it.") from None
    if not info.private:
        raise StoreError(f"{repo_id} is PUBLIC. Make it private first; nothing is uploaded to a public repo.")
    if write:
        try:
            retried(lambda: client.auth_check(repo_id, repo_type=repo_type, write=True), f"checking {repo_id}")
        except (RepositoryNotFoundError, GatedRepoError, HfHubHTTPError) as err:
            raise StoreError(f"the token cannot write to {repo_id} ({type(err).__name__}). "
                             "It needs write access to this repo.") from None
    return {"repo": repo_id, "type": repo_type, "private": True, "writable": write or None}


def listing(kind: str) -> list[str]:
    repo_id, repo_type = repo(kind)
    client = api()
    return retried(lambda: client.list_repo_files(repo_id, repo_type=repo_type), f"listing {repo_id}")


def upload(kind: str, files: dict[str, Path]) -> None:
    """Upload files, given as {path in the repo: local file}, in one commit: all of them appear, or none.

    One commit for several files also keeps the number of commits low; Hugging Face limits commits per hour.
    """
    from huggingface_hub import CommitOperationAdd

    repo_id, repo_type = repo(kind)
    client = api()
    names = sorted(files)

    def commit():  # the operations are built again for every attempt
        operations = [CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(files[name])) for name in names]
        return client.create_commit(repo_id, operations, commit_message="add " + ", ".join(names), repo_type=repo_type)

    retried(commit, f"uploading {names[0]}")


def squash(kind: str) -> bool:
    """Drop the repo's history, keeping only the current files. Returns False if that did not work.

    A training run replaces its checkpoint after every epoch. Without this, every old
    version stays in the repo's history and counts against the storage quota.
    """
    repo_id, repo_type = repo(kind)
    client = api()
    try:
        retried(lambda: client.super_squash_history(repo_id, repo_type=repo_type,
                                                    commit_message="keep the current files only"),
                f"squashing the history of {repo_id}", attempts=2)
        return True
    except Exception as err:  # noqa: BLE001 - the files themselves are safe; only old versions stay
        print(f"  could not squash the history of {repo_id} ({type(err).__name__}); old versions remain", flush=True)
        return False


def download(kind: str, path_in_repo: str, local_dir: Path) -> Path:
    """Download one file into `local_dir` (keeping its path inside the repo) and return where it is."""
    repo_id, repo_type = repo(kind)
    client = api()
    return Path(retried(lambda: client.hf_hub_download(repo_id, path_in_repo, repo_type=repo_type,
                                                       local_dir=str(local_dir)), f"downloading {path_in_repo}"))


def main() -> int:
    if sys.argv[1:] != ["check"]:
        print(__doc__)
        return 2
    name = retried(lambda: api().whoami(), "whoami").get("name")
    print(f"token belongs to: {name}")
    failed = False
    for kind in KINDS:
        try:
            found = check(kind)
            files = listing(kind)
            print(f"{kind:<12} {found['repo']} ({found['type']}): private, writable, {len(files)} files")
        except StoreError as err:
            failed = True
            print(f"{kind:<12} PROBLEM: {err}")
    print("Hugging Face check:", "FAILED" if failed else "OK")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run_masked(main))
