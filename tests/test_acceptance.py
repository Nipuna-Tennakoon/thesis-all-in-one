"""Tests for common/acceptance.py: the spec section 12 checks pass on the real data and fail
on wrong values."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from common import acceptance, baselines, metrics
from common.data import load_study_a, study_a_splits
from common.windows import eval_origins, target_windows


@pytest.fixture(scope="module")
def series(real_cfg):
    return load_study_a(real_cfg)


def _persistence_rows(cfg, series):
    frames = []
    for split in study_a_splits(cfg):
        origins = eval_origins(split, 6)
        frames.append(pd.DataFrame({
            "model": "persistence", "split": split.name,
            "h": np.tile(np.arange(1, 7), origins.size), "lead_min": np.tile(np.arange(10, 70, 10), origins.size),
            "y_true": target_windows(series.y, origins, 6).reshape(-1),
            "y_pred": baselines.persistence(series.y, origins, 6).reshape(-1)}))
    return metrics.per_horizon(pd.concat(frames))


def test_value_checks_round_to_four_decimals(capsys):
    acceptance.check_value("demo", 2.49464, 2.4946)
    assert "demo: passed" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="2.4947 differs"):
        acceptance.check_value("demo", 2.49466, 2.4946)
    with pytest.raises(AssertionError, match="differ from the spec values"):
        acceptance.check_values("demo", [1.0, 2.0], [1.0, 2.0001])


def test_ac1_and_ac1b_pass_on_persistence(real_cfg, series):
    assert round(acceptance.check_ac1(series, study_a_splits(real_cfg)[-1]), 4) == acceptance.AC1_MSE
    rows = _persistence_rows(real_cfg, series)
    acceptance.check_ac1b(rows)
    wrong = rows.copy()
    wrong.loc[(wrong["split"] == "F3") & (wrong["h"] == 6), "mse"] += 1e-3
    with pytest.raises(AssertionError, match=r"AC1b\s+F3"):
        acceptance.check_ac1b(wrong)
    with pytest.raises(AssertionError, match="origins"):
        acceptance.check_ac1b(rows.assign(n_origins=1152))


def test_ac7_reads_the_test_rows():
    rows = pd.DataFrame({"split": "test", "h": range(1, 7), "n_origins": 1147, "mse": acceptance.AC7_MSE})
    acceptance.check_ac7(rows)
    with pytest.raises(AssertionError, match="AC7"):
        acceptance.check_ac7(rows.assign(mse=rows["mse"] + 0.01))


def test_ac8_local_file_and_hash(real_cfg, series):
    acceptance.check_ac8(real_cfg, series.file)
    with pytest.raises(AssertionError, match="came from drive"):
        acceptance.check_ac8(real_cfg, dataclasses.replace(series.file, source="drive"))
    with pytest.raises(AssertionError, match="SHA-256"):
        acceptance.check_ac8(real_cfg, dataclasses.replace(series.file, sha256="0" * 64))
