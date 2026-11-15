"""Expert outputs: the file format and the alignment checks (docs/PLAN.md §5.3, §13)."""
from __future__ import annotations

import numpy as np
import pytest

from protocol import dumps, splits


def log_softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype(np.float64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    return (shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))).astype(np.float32)


def random_logp(rng, n, sharpness=4.0):
    return log_softmax(rng.normal(0, sharpness, (n, dumps.NUM_CLASSES)))


def test_write_and_read_keep_rows_in_order(tmp_path):
    rng = np.random.default_rng(0)
    logp = random_logp(rng, 5000)
    lost = rng.random(5000) < 0.1
    path = dumps.write_frame(tmp_path, "cenet", 6, 12, logp, extras={"lost_pixel": lost})
    assert path == tmp_path / "cenet" / "sequences" / "06" / "000012.npy"

    stored = dumps.read_frame(tmp_path, "cenet", 6, 12)
    assert stored.dtype == np.float16 and stored.shape == (5000, 19)
    assert np.abs(np.exp(stored.astype(np.float64)) - np.exp(logp.astype(np.float64))).max() < 1e-3
    top2 = np.sort(logp, axis=1)[:, -2:]
    clear = top2[:, 1] - top2[:, 0] > 0.01            # float16 cannot separate closer values near the top
    assert clear.mean() > 0.99 and np.array_equal(stored.argmax(axis=1)[clear], logp.argmax(axis=1)[clear])
    assert np.array_equal(dumps.read_frame(tmp_path, "cenet", 6, 12, extra="lost_pixel"), lost)
    assert np.array_equal(dumps.read_frame(tmp_path, "cenet", 6, 12, mmap=True), stored)
    assert not list(tmp_path.rglob("*.tmp"))


def test_every_stored_row_sums_to_one_within_the_tolerance():
    rng = np.random.default_rng(1)
    uniform = np.full((1, 19), np.log(1 / 19), dtype=np.float32)
    logp = np.concatenate([uniform, random_logp(rng, 200_000, sharpness=0.3), random_logp(rng, 50_000)])
    stored = dumps.to_fp16(logp)
    assert dumps.row_sum_error(stored).max() <= dumps.SUM_TOLERANCE
    assert np.array_equal(stored, logp.astype(np.float16))       # ordinary rows are plain nearest rounding
    assert dumps.row_sum_error(stored)[0] > 0.0008               # the uniform row is the worst ordinary case


def test_a_row_outside_the_tolerance_is_corrected_by_single_float16_steps(monkeypatch):
    """Rows that break the real tolerance are contrived, so the correction is tested with a tighter one."""
    monkeypatch.setattr(dumps, "SUM_TOLERANCE", 4e-4)
    rng = np.random.default_rng(6)
    uniform = np.full((1, 19), np.log(1 / 19), dtype=np.float32)
    logp = np.concatenate([uniform, random_logp(rng, 100_000, sharpness=0.3)])
    nearest = logp.astype(np.float16)
    before = dumps.row_sum_error(nearest)
    assert (before > 4e-4).sum() > 100                            # many rows need the correction now
    stored = dumps.to_fp16(logp)
    assert dumps.row_sum_error(stored).max() <= 4e-4
    untouched = before <= 4e-4
    assert np.array_equal(stored[untouched], nearest[untouched])
    assert np.abs(stored.astype(np.float64) - nearest.astype(np.float64)).max() <= 0.02   # only small moves


@pytest.mark.parametrize("bad, message", [
    (lambda x: x[:, :18], "shape"),
    (lambda x: x.reshape(-1), "shape"),
    (lambda x: np.where(np.arange(19) == 3, np.nan, x), "NaN"),
    (lambda x: x + 1.0, "not log-probabilities"),                # logits, not normalised
    (lambda x: np.exp(x), "not log-probabilities"),              # probabilities instead of their logs
    (lambda x: x.astype(np.int32), "floating"),
])
def test_wrong_outputs_are_refused(bad, message):
    logp = random_logp(np.random.default_rng(2), 100)
    with pytest.raises(dumps.DumpError, match=message):
        dumps.to_fp16(bad(logp))


def test_outputs_for_expert_train_frames_are_refused(tmp_path):
    logp = random_logp(np.random.default_rng(3), 10)
    with pytest.raises(splits.ProtocolError):
        dumps.write_frame(tmp_path, "spunet", 7, 0, logp)            # sequence 07 trains the experts
    assert not list(tmp_path.rglob("*.npy"))
    with pytest.raises(dumps.DumpError, match="unknown expert"):
        dumps.write_frame(tmp_path, "pointnet", 6, 0, logp)
    with pytest.raises(dumps.DumpError, match="extra 'lost_pixel'"):
        dumps.write_frame(tmp_path, "cenet", 6, 0, logp, extras={"lost_pixel": np.zeros(9, dtype=bool)})
    assert not list(tmp_path.rglob("0*.npy"))                         # nothing half-written is left as done


def test_check_frame_passes_a_good_output_and_measures_accuracy():
    rng = np.random.default_rng(4)
    labels = rng.integers(0, 19, 4000)
    logits = rng.normal(0, 1, (4000, 19))
    logits[np.arange(4000), labels] += 6            # the expert is right almost everywhere
    labels[:400] = 255                               # unlabeled points are not scored
    result = dumps.check_frame(dumps.to_fp16(log_softmax(logits)), 4000, labels)
    assert result["problems"] == [] and result["rows"] == 4000 and result["scored_points"] == 3600
    assert result["correct"] / result["scored_points"] > 0.95


def test_check_frame_finds_misaligned_and_malformed_outputs():
    rng = np.random.default_rng(5)
    labels = rng.integers(0, 19, 3000)
    logits = rng.normal(0, 1, (3000, 19))
    logits[np.arange(3000), labels] += 6
    good = dumps.to_fp16(log_softmax(logits))

    assert "2999 rows but the scan has 3000 points" in dumps.check_frame(good[:-1], 3000)["problems"][0]
    assert "float16" in dumps.check_frame(good.astype(np.float32), 3000)["problems"][0]
    broken = good.copy()
    broken[7, 2] = np.inf
    assert "NaN or infinity" in dumps.check_frame(broken, 3000)["problems"][0]
    logits16 = (good.astype(np.float32) + 0.5).astype(np.float16)     # logits stored instead of log-probabilities
    assert "sums differ from 1" in dumps.check_frame(logits16, 3000)["problems"][0]

    # rows in another point order pass the form checks; only the accuracy shows it
    shuffled = dumps.check_frame(good[rng.permutation(3000)], 3000, labels)
    assert shuffled["problems"] == [] and shuffled["correct"] / shuffled["scored_points"] < 0.2


def test_a_stored_output_is_written_back_bit_for_bit(tmp_path):
    """Outputs that come back from the outputs repo are float16 already; rounding them again must not happen."""
    rng = np.random.default_rng(3)
    stored = dumps.to_fp16(random_logp(rng, 2000, sharpness=1.0))
    assert dumps.row_sum_error(stored).max() > dumps.SUM_TOLERANCE / 10     # float16 moved the row sums a little,
    with pytest.raises(dumps.DumpError, match="not log-probabilities"):     # so the first-time writer refuses them
        dumps.write_frame(tmp_path, "cenet", 6, 5, stored)
    flags = rng.random(2000) < 0.5
    path = dumps.write_stored(tmp_path, "cenet", 6, 5, stored, extras={"lost_pixel": flags})
    back = np.load(path)
    assert back.dtype == np.float16 and np.array_equal(back, stored)
    assert np.array_equal(dumps.read_frame(tmp_path, "cenet", 6, 5, extra="lost_pixel"), flags)


def test_write_stored_takes_only_the_stored_form(tmp_path):
    stored = dumps.to_fp16(random_logp(np.random.default_rng(4), 50))
    bad = stored.copy()
    bad[7, 2] = np.nan
    for wrong, message in ((stored.astype(np.float32), "float16"), (bad, "NaN"), (stored[:, :18], "shape"),
                           (np.zeros((50, 19), dtype=np.float16), "sums differ")):
        with pytest.raises(dumps.DumpError, match=message):
            dumps.write_stored(tmp_path, "spunet", 6, 0, wrong)
    with pytest.raises(dumps.DumpError, match="extra"):
        dumps.write_stored(tmp_path, "cenet", 6, 0, stored, extras={"lost_pixel": np.zeros(49, dtype=bool)})
    with pytest.raises(splits.ProtocolError):
        dumps.write_stored(tmp_path, "spunet", 7, 0, stored)
    assert not list(tmp_path.rglob("*.npy"))
