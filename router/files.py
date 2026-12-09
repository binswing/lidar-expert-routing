"""The small fitted files of the router side, and the checks that tie them to the experts (docs/PLAN.md §7).

    router/temperatures.json     one temperature per expert        scripts/fit_temperatures.py
    router/feature_stats.json    mean and std of every router input scripts/fit_feature_stats.py
    router/feature_stats_t1.json the same at T = 1 for both experts   scripts/fit_feature_stats.py --unit-temperatures
    router/feature_stats_neighbourhood.json  the same for the 76 neighbourhood inputs   scripts/fit_neighbourhood_stats.py
    router/weights.json          the weights of baselines 4 and 5   scripts/fit_weights.py

The names are paths inside the private checkpoint repo and under results/. Each
file records which expert checkpoints it was fitted for. A file fitted for other
checkpoints, or for other temperatures, is never used: the readers return the reason
instead of the content. Needs no torch.
"""
from __future__ import annotations

import json
from pathlib import Path

from protocol import dumps

TEMPERATURES = "router/temperatures.json"
FEATURE_STATS = "router/feature_stats.json"
FEATURE_STATS_UNIT = "router/feature_stats_t1.json"   # for the RQ2 ablation "T_k = 1" (PLAN §10)
FEATURE_STATS_CONTEXT = "router/feature_stats_neighbourhood.json"   # for the RQ2 ablation "per-point vs neighbourhood"
WEIGHTS = "router/weights.json"


def expert_sources(dump_root: Path) -> dict:
    """{expert: content of <dump_root>/<expert>/source.json, or {} if there is none}."""
    sources = {}
    for expert in dumps.EXPERTS:
        path = Path(dump_root) / expert / "source.json"
        sources[expert] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return sources


def _other_checkpoint(what: str, path: Path, expert: str, fitted_for: dict, sources: dict) -> str | None:
    ours, theirs = sources[expert].get("checkpoint_sha256"), fitted_for.get("checkpoint_sha256")
    if not ours or ours != theirs:
        return (f"the {what} of {expert} in {path} was fitted for checkpoint {str(theirs)[:12]}, "
                f"the outputs on disk come from {str(ours)[:12]}")
    return None


def read_temperatures(path: Path, sources: dict) -> tuple[dict | None, str | None]:
    """({expert: T}, None) from a file of scripts/fit_temperatures.py, or (None, why it cannot be used)."""
    fitted = json.loads(Path(path).read_text(encoding="utf-8"))
    temperatures = {}
    for expert in dumps.EXPERTS:
        entry = fitted["experts"].get(expert)
        if entry is None:
            return None, f"{path} has no temperature for {expert}"
        refusal = _other_checkpoint("temperature", path, expert, entry["source"], sources)
        if refusal:
            return None, refusal
        temperatures[expert] = float(entry["temperature"])
    return temperatures, None


def read_feature_stats(path: Path, sources: dict, temperatures: dict, names: list[str]) -> tuple[dict | None, str | None]:
    """(the content of a file of scripts/fit_feature_stats.py, None), or (None, why it cannot be used).

    The statistics hold for one list of inputs, computed from the outputs of one pair
    of checkpoints at one pair of temperatures; all three must be the ones in use.
    """
    stats = json.loads(Path(path).read_text(encoding="utf-8"))
    if "log_q" not in stats:
        return None, f"{path} has no statistics of the experts' log-probabilities: run scripts/fit_feature_stats.py again"
    if stats["features"] != list(names):
        return None, f"{path} describes the inputs {stats['features']}, the code computes {list(names)}"
    for expert in dumps.EXPERTS:
        refusal = _other_checkpoint("input statistics", path, expert, stats["sources"].get(expert, {}), sources)
        if refusal:
            return None, refusal
    if stats["temperatures"] != {expert: temperatures[expert] for expert in dumps.EXPERTS}:
        return None, (f"{path} was computed at the temperatures {stats['temperatures']}, "
                      f"the ones in use are {temperatures}")
    return stats, None


def read_context_stats(path: Path, sources: dict, temperatures: dict, names: list[str], k: int) -> tuple[dict | None, str | None]:
    """(the content of a file of scripts/fit_neighbourhood_stats.py, None), or (None, why it cannot be used).

    The statistics hold for one list of neighbourhood inputs over k neighbours, computed from the outputs of one
    pair of checkpoints at one pair of temperatures; all of them must be the ones in use.
    """
    stats = json.loads(Path(path).read_text(encoding="utf-8"))
    if stats.get("features") != list(names):
        return None, f"{path} does not describe the {len(names)} neighbourhood inputs the code computes"
    if stats.get("neighbours") != k:
        return None, f"{path} was computed over {stats.get('neighbours')} neighbours, the code uses {k}"
    for expert in dumps.EXPERTS:
        refusal = _other_checkpoint("neighbourhood statistics", path, expert, stats["sources"].get(expert, {}), sources)
        if refusal:
            return None, refusal
    if stats["temperatures"] != {expert: temperatures[expert] for expert in dumps.EXPERTS}:
        return None, (f"{path} was computed at the temperatures {stats['temperatures']}, "
                      f"the ones in use are {temperatures}")
    return stats, None


def read_weights(path: Path, sources: dict, temperatures: dict) -> tuple[dict | None, str | None]:
    """(the content of a file of scripts/fit_weights.py, None), or (None, why it cannot be used).

    The weights hold for the outputs of one pair of checkpoints at one pair of temperatures.
    """
    fitted = json.loads(Path(path).read_text(encoding="utf-8"))
    for expert in dumps.EXPERTS:
        refusal = _other_checkpoint("weights", path, expert, fitted["sources"].get(expert, {}), sources)
        if refusal:
            return None, refusal
    if fitted["temperatures"] != {expert: temperatures[expert] for expert in dumps.EXPERTS}:
        return None, f"{path} was fitted at the temperatures {fitted['temperatures']}, the ones in use are {temperatures}"
    for method in ("class_weights", "global_weights"):
        if method not in fitted:
            return None, f"{path} has no {method}"
    return fitted, None
