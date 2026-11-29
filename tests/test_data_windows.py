"""Tests for common/data.py, windows.py and scaling.py (spec SP1-SP4, FT3-FT5, FT10, ME6, PP1, AC3, AC5)."""
from __future__ import annotations

import numpy as np
import pytest

from common.data import load_study_a, study_a_splits
from common.scaling import MinMaxScaler
from common.windows import (check_targets_inside, eval_origins, input_windows, target_windows,
                            train_metric_origins, train_origins)


@pytest.fixture(scope="module")
def series(real_cfg):
    return load_study_a(real_cfg)


def test_study_a_series(series):
    """DA1: 5,760 rows at 10 min, 2024-08-01 06:40 to 2024-09-10 06:30, no missing values."""
    assert len(series) == 5760 and not np.isnan(series.y).any()
    assert str(series.time[0]) == "2024-08-01 06:40:00"
    assert str(series.time[4607]) == "2024-09-02 06:30:00"   # end of development (SP1)
    assert str(series.time[4608]) == "2024-09-02 06:40:00"   # first test row (SP1)
    assert str(series.time[-1]) == "2024-09-10 06:30:00"
    assert series.file.source == "local" and series.file.sha256 == series.file.expected_sha256


def test_splits(real_cfg, series):
    """SP1-SP4: five expanding folds over 768-row blocks, then the 1,152-row test set."""
    splits = study_a_splits(real_cfg)
    assert [s.name for s in splits] == ["F1", "F2", "F3", "F4", "F5", "test"]
    assert [(s.train_end, s.eval_start, s.eval_end) for s in splits[:5]] == [
        (768 * k, 768 * k, 768 * (k + 1) - 1) for k in range(1, 6)]
    test = splits[-1]
    assert (test.train_end, test.eval_start, test.eval_end, test.n_eval) == (4608, 4608, 5759, 1152)
    starts = [str(series.time[s.eval_start])[5:16] for s in splits[:5]]
    assert starts == ["08-06 14:40", "08-11 22:40", "08-17 06:40", "08-22 14:40", "08-27 22:40"]  # SP2


def test_origin_and_sample_counts(real_cfg):
    """FT10: 763 origins per fold, 1,147 on the test set (4,607 .. 5,753); 768k - 77 samples
    in fold k (691 .. 3,763) and 4,531 for the final model."""
    L, H = real_cfg.study_a.lookback, real_cfg.study_a.horizon
    splits = study_a_splits(real_cfg)
    assert [len(eval_origins(s, H)) for s in splits[:5]] == [763] * 5
    test_origins = eval_origins(splits[-1], H)
    assert (len(test_origins), test_origins[0], test_origins[-1]) == (1147, 4607, 5753)
    assert [len(train_origins(s.n_train, L, H)) for s in splits[:5]] == [768 * k - 77 for k in range(1, 6)]
    assert len(train_origins(4608, L, H)) == 4531
    assert train_metric_origins(768, H, 240)[[0, -1]].tolist() == [239, 761]  # ME6


def test_no_training_target_reaches_the_evaluation_block(real_cfg):
    """AC3, FT5: every training target lies before the first validation (or test) row."""
    L, H = real_cfg.study_a.lookback, real_cfg.study_a.horizon
    for split in study_a_splits(real_cfg):
        check_targets_inside(train_origins(split.n_train, L, H), H, 0, split.eval_start)
        check_targets_inside(eval_origins(split, H), H, split.eval_start, split.eval_end + 1)  # FT3
    with pytest.raises(AssertionError, match="AC3"):
        check_targets_inside(np.array([761, 762]), H, 0, 768)  # 762 + 6 = 768 is a validation row


def test_windows_hold_the_right_rows():
    y = np.arange(100, dtype=float)
    origins = np.array([71, 80])
    assert input_windows(y, origins, 72)[1].tolist() == list(range(9, 81))
    assert target_windows(y, origins, 6)[0].tolist() == [72, 73, 74, 75, 76, 77]
    with pytest.raises(ValueError):
        input_windows(y, np.array([70]), 72)
    with pytest.raises(ValueError):
        target_windows(y, np.array([95]), 6)


def test_scaler_is_fitted_on_training_rows_only(tmp_path, real_cfg, series):
    """PP1, AC5: min and max of the training rows; later rows are transformed unchanged."""
    split = study_a_splits(real_cfg)[0]
    train = series.y[: split.train_end]
    scaler = MinMaxScaler.fit(train)
    scaler.check_fitted_on(train)  # AC5
    scaled = scaler.transform(series.y)
    assert scaled[: split.train_end].min() == 0.0 and scaled[: split.train_end].max() == 1.0
    assert np.allclose(scaler.inverse(scaled), series.y, rtol=0, atol=1e-9)
    with pytest.raises(AssertionError, match="AC5"):
        scaler.check_fitted_on(series.y)  # the whole series has another range
    scaler.save(tmp_path / "scaler.json")
    assert MinMaxScaler.load(tmp_path / "scaler.json") == scaler  # MO1
