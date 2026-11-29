"""Tests for common/metrics.py and common/dm_test.py (spec ME1-ME4, MT2-MT4, AC4, AC9, ST1)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from common import io, metrics
from common.dm_test import dm_test, holm

RUN = {"run_id": "r1", "timestamp_utc": "2026-11-29T00:00:00Z", "config_sha256": "c" * 64, "commit": "abc"}


def _forecasts(model: str, split: str, n: int, H: int = 6, offset: float = 0.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y_true = rng.normal(200, 2, (n, H))
    y_pred = y_true + rng.normal(offset, 1, (n, H))
    times = pd.date_range("2024-09-02 06:30", periods=n, freq="10min").strftime(io.TIME_FORMAT)
    h = np.tile(np.arange(1, H + 1), n)
    return pd.DataFrame({"study": "A", "model": model, "seed": 2021, "split": split,
                         "origin_time": np.repeat(times, H), "h": h, "lead_min": 10 * h,
                         "y_true": y_true.ravel(), "y_pred": y_pred.ravel()})


def test_per_horizon_metrics():
    frame = _forecasts("lstm", "test", 50)
    table = metrics.per_horizon(frame)
    assert table["h"].tolist() == [1, 2, 3, 4, 5, 6] and set(table["n_origins"]) == {50}
    one = frame[frame["h"] == 3]
    e = one["y_pred"] - one["y_true"]
    row = table[table["h"] == 3].iloc[0]
    assert np.isclose(row["mse"], np.mean(e ** 2)) and np.isclose(row["rmse"], np.sqrt(np.mean(e ** 2)))
    assert np.isclose(row["mae"], np.mean(np.abs(e))) and row["lead_min"] == 30


def test_test_metrics_rows_fit_the_shared_csv(real_cfg, tmp_path):
    """MT2: the rows have exactly the Study A columns and are written as an update."""
    rows = metrics.test_metrics_rows(_forecasts("lstm", "test", 40), real_cfg, RUN)
    assert set(rows.columns) == set(io.STUDY_A_TEST.columns) and len(rows) == 6
    assert set(rows["family"]) == {"deep_learning"} and set(rows["study"]) == {"A"}
    io.upsert_rows(tmp_path / "test_metrics.csv", rows, io.STUDY_A_TEST)


def test_fold_metrics_rows(real_cfg):
    """MT3, ME6: validation rows from F1..F5, training rows from the in-sample forecasts."""
    evals = pd.concat([_forecasts("ar", f"F{k}", 30, seed=k) for k in range(1, 6)] + [_forecasts("ar", "test", 30)])
    train = pd.concat([_forecasts("ar", f"F{k}", 60, seed=10 + k) for k in range(1, 6)])
    rows = metrics.fold_metrics_rows(evals, train, real_cfg, RUN)
    assert set(rows.columns) == set(io.FOLD.columns) and len(rows) == 5 * 6 * 2
    assert sorted(set(rows["fold"])) == [1, 2, 3, 4, 5] and set(rows["split"]) == {"train", "val"}
    foundation = metrics.fold_metrics_rows(evals.assign(model="timesfm"), None, real_cfg, RUN)
    assert set(foundation["split"]) == {"val"}  # no training error for foundation models (ME6)


def test_cv_summary_uses_the_sample_sd():
    """ME4: Tables 6.1/6.2 use the sample sd, e.g. AR validation MSE 16.3395 +/- 3.6887."""
    folds = [20.7170, 12.6746, 12.4551, 17.0003, 18.8507]
    rows = pd.DataFrame({"model": "ar", "family": "statistical", "fold": range(1, 6), "h": 1, "split": "val",
                         "mse": folds, "rmse": np.sqrt(folds), "mae": folds, "run_id": "r"})
    summary = metrics.cv_summary(rows).iloc[0]
    assert (round(summary["mse_mean"], 4), round(summary["mse_std"], 4), summary["mse_count"]) == (16.3395, 3.6887, 5)


def test_skill_and_mean_over_h():
    """ME2, ME3."""
    table = pd.DataFrame({"model": ["persistence", "lstm"] * 2, "split": "test", "h": [1, 1, 2, 2],
                          "mse": [2.0, 1.5, 4.0, 5.0], "rmse": 1.0, "mae": 1.0})
    skill = metrics.skill_vs_reference(table, "persistence").set_index(["model", "h"])["skill_pct"]
    assert skill[("lstm", 1)] == pytest.approx(25.0) and skill[("lstm", 2)] == pytest.approx(-25.0)
    assert metrics.mean_over_h(table).set_index("model").loc["lstm", "mse"] == pytest.approx(3.25)


def test_common_origins_and_recompute_checks(real_cfg):
    """AC4 and AC9."""
    a, b = _forecasts("lstm", "test", 20), _forecasts("gru", "test", 20, seed=3)
    metrics.check_common_origins({"lstm": a, "gru": b})
    with pytest.raises(AssertionError, match="AC4"):
        metrics.check_common_origins({"lstm": a, "gru": b.iloc[:-6]})
    stored = metrics.test_metrics_rows(a, real_cfg, RUN)
    metrics.recompute_check(stored, metrics.test_metrics_rows(a, real_cfg, RUN), ("model", "h"))
    changed = stored.copy()
    changed.loc[0, "mse"] += 1e-6
    with pytest.raises(AssertionError, match="AC9"):
        metrics.recompute_check(changed, metrics.test_metrics_rows(a, real_cfg, RUN), ("model", "h"))


def test_dm_at_h1_is_the_paired_t_test():
    """ST1: with h = 1 the HLN-corrected DM statistic equals the one-sample t-test of the loss
    differential, with the same t(n-1) p-value."""
    rng = np.random.default_rng(7)
    e_a, e_b = rng.normal(0, 1.0, 300), rng.normal(0, 1.1, 300)
    result = dm_test(e_a, e_b, h=1)
    t = stats.ttest_1samp(e_a ** 2 - e_b ** 2, 0.0)
    assert np.isclose(result.statistic, t.statistic) and np.isclose(result.p_value, t.pvalue)


def test_dm_at_longer_horizons():
    """ST1: HAC variance with lag h-1 and the HLN factor, computed by hand."""
    rng = np.random.default_rng(11)
    noise = rng.normal(0, 1, 503)
    e_a = noise[3:] + 0.6 * noise[2:-1] + 0.4 * noise[1:-2]   # MA(2) errors, like a 3-step forecast
    e_b = rng.normal(0, 1.05, 500)
    h, n = 3, 500
    d = e_a ** 2 - e_b ** 2
    c = d - d.mean()
    lrv = (c @ c + 2 * sum(c[k:] @ c[:-k] for k in (1, 2))) / n
    expected = d.mean() / np.sqrt(lrv / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    result = dm_test(e_a, e_b, h=h)
    assert np.isclose(result.statistic, expected)
    assert np.isclose(result.p_value, 2 * stats.t(n - 1).sf(abs(expected)))
    assert np.isclose(dm_test(e_a, e_b, h=h, alternative="less").p_value, stats.t(n - 1).cdf(expected))


def test_dm_without_positive_variance_reports_nan():
    """The spec fixes no fallback, so a non-positive long-run variance gives NaN, not a guess."""
    d_pattern = np.tile([1.0, -1.0], 50)
    e_a = np.sqrt(np.abs(d_pattern) + 1 + d_pattern)   # e_a^2 - e_b^2 alternates +1, -1
    e_b = np.sqrt(np.abs(d_pattern) + 1)
    result = dm_test(e_a, e_b, h=2)
    assert result.long_run_variance <= 0 and np.isnan(result.statistic) and np.isnan(result.p_value)


def test_holm_matches_statsmodels():
    """ST1: Holm step-down adjustment, NaN kept out of the family."""
    from statsmodels.stats.multitest import multipletests
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.2])
    assert np.allclose(holm(p), multipletests(p, method="holm")[1])
    with_nan = holm(np.array([0.01, np.nan, 0.04]))
    assert np.isnan(with_nan[1]) and np.allclose(with_nan[[0, 2]], multipletests([0.01, 0.04], method="holm")[1])
