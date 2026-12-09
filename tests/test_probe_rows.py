"""The probe of RQ5's rule (scripts/probe_rows.py): rows as CENet's projection assigns them, laser lines from the point
order, and the script on synthetic scans. Made-up data only."""
from __future__ import annotations

import sys

import numpy as np

import synthetic_scans as synthetic
from eval import metrics
from protocol import splits
from scripts import _common, probe_rows


def at_pitch(degrees: list[float], distance: float = 10.0) -> np.ndarray:
    pitch = np.radians(np.asarray(degrees, dtype=np.float64))
    return np.stack([distance * np.cos(pitch), np.zeros_like(pitch), distance * np.sin(pitch)], axis=1)


def test_rows_follow_cenets_projection_from_plus_3_to_minus_25_degrees():
    rows = probe_rows.rows_of(at_pitch([2.9, -11.0 + 1e-4, -24.9, 10.0, -40.0]))
    assert rows.tolist() == [0, 31, 63, 0, 63]          # outside the field of view: the first or the last row
    width = 28.0 / 64                                   # degrees per row
    centres = [3.0 - (r + 0.5) * width for r in range(64)]
    assert probe_rows.rows_of(at_pitch(centres)).tolist() == list(range(64))


def test_lines_start_where_the_azimuth_jumps_round_and_their_pitch_falls():
    points, _ = synthetic.scan(np.random.default_rng(0), rows=16, columns=360)
    lines = probe_rows.lines_of(points[:, :3])
    assert lines.max() + 1 == 16 and (np.diff(lines) >= 0).all()
    result = probe_rows.probe(points[:, :3], metrics.load_config()["range_bins"])
    assert result["lines"] == 16 and result["lines_falling"] == 1.0
    assert result["line_pitch_spread_median"] < 1e-3   # one laser, one pitch
    assert 0.4 < result["lines_even"]["all"] < 0.6 and 0 <= result["rows_even"]["all"] <= 1
    assert result["points"] == len(points) and result["empty_rows"] >= 64 - 16


def test_the_script_reads_scans_only_and_refuses_missing_ones(tmp_path, monkeypatch, capsys):
    names = [splits.frame_id(6, i) for i in range(3)]
    monkeypatch.setattr(splits, "frames", lambda role: tuple(names))
    synthetic.write_tree(tmp_path, {6: [0, 1, 2]})
    for f in (tmp_path / "dataset" / "sequences" / "06" / "labels").iterdir():
        f.unlink()                                      # no label is needed
    monkeypatch.setattr(sys, "argv", ["probe_rows.py", "--data-root", str(tmp_path), "--frames", "3",
                                      "--compare-upstream", "0"])
    assert _common.run_masked(probe_rows.main) == 0
    out = capsys.readouterr().out
    assert "=== RQ5 probe on router_dev: 3 scans" in out and "lines per scan: median 16" in out and out.isascii()
    monkeypatch.setattr(sys, "argv", ["probe_rows.py", "--data-root", str(tmp_path / "nowhere"), "--frames", "3"])
    assert _common.run_masked(probe_rows.main) == 1 and "STOP:" in capsys.readouterr().out
