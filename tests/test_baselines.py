"""Tests for common/baselines.py against the spec's acceptance values (AC1, AC1b, AC2, AC7)
and against statsmodels' own forecasts (FT8)."""
from __future__ import annotations

import numpy as np
import pytest

from common import acceptance
from common import baselines as B
from common.data import load_study_a, study_a_splits
from common.windows import eval_origins, target_windows

# spec section 12 check values, kept once in common/acceptance.py
AC1B = {split: list(values) for split, values in acceptance.AC1B_MSE.items()}
AC7 = list(acceptance.AC7_MSE)


@pytest.fixture(scope="module")
def y(real_cfg):
    return load_study_a(real_cfg).y


@pytest.fixture(scope="module")
def test_split(real_cfg):
    return study_a_splits(real_cfg)[-1]


@pytest.fixture(scope="module")
def arima_params(real_cfg, y, test_split):
    return B.fit_state_space(y[: test_split.train_end], real_cfg.models.arima)


def _mse_by_h(forecast, y, origins, horizon):
    return np.round(((forecast - target_windows(y, origins, horizon)) ** 2).mean(axis=0), 4).tolist()


def test_ac1_persistence_one_step(y, test_split):
    """AC1: one step on all 1,152 test rows gives MSE 2.4946."""
    origins = np.arange(test_split.eval_start - 1, test_split.eval_end)
    assert round(float(np.mean((B.persistence(y, origins, 1)[:, 0] - y[origins + 1]) ** 2)), 4) == acceptance.AC1_MSE
    assert origins.size == 1152 and np.array_equal(origins, acceptance.one_step_test_origins(test_split))


def test_ac1b_persistence_on_common_origins(real_cfg, y):
    """AC1b: H = 6 on the common origins (1,147 test, 763 per fold)."""
    H = real_cfg.study_a.horizon
    for split in study_a_splits(real_cfg):
        origins = eval_origins(split, H)
        assert _mse_by_h(B.persistence(y, origins, H), y, origins, H) == AC1B[split.name], split.name


def test_ac2_arima_one_step(real_cfg, y, test_split, arima_params):
    """AC2: ARIMA(1,0,5) fitted on development, updated with the test values, one step on
    1,152 rows gives MSE 2.3913."""
    origins = np.arange(test_split.eval_start - 1, test_split.eval_end)
    forecast = B.state_space_forecasts(y, origins, 1, real_cfg.models.arima, arima_params)
    assert round(float(np.mean((forecast[:, 0] - y[origins + 1]) ** 2)), 4) == acceptance.AC2_MSE
    series = load_study_a(real_cfg)  # the notebook's check gives the same value
    assert round(acceptance.check_ac2(series, test_split, real_cfg.models.arima, arima_params), 4) == acceptance.AC2_MSE


def test_ac7_arima_six_steps(real_cfg, y, test_split, arima_params):
    """AC7: ARIMA(1,0,5) from the filtered state on the 1,147 test origins."""
    H = real_cfg.study_a.horizon
    origins = eval_origins(test_split, H)
    forecast = B.state_space_forecasts(y, origins, H, real_cfg.models.arima, arima_params)
    assert _mse_by_h(forecast, y, origins, H) == AC7


def test_filtered_state_equals_append_and_forecast(real_cfg, y, test_split, arima_params):
    """FT8: identical to statsmodels' append(refit=False) + forecast(H) at each origin."""
    H = real_cfg.study_a.horizon
    origins = np.array([4607, 4608, 5000, 5753])
    ours = B.state_space_forecasts(y, origins, H, real_cfg.models.arima, arima_params)
    fitted = B.state_space_model(y[: test_split.train_end], real_cfg.models.arima).filter(arima_params)
    for row, t in enumerate(origins):
        reference = fitted.append(y[test_split.train_end: t + 1], refit=False) if t >= test_split.train_end else fitted
        assert np.allclose(ours[row], reference.forecast(H), rtol=0, atol=1e-9)


@pytest.mark.parametrize("estimator, trend, seasonal", [("SARIMAX", "n", (1, 1, 1, 12)),
                                                         ("SARIMAX", "c", (0, 1, 1, 12)),
                                                         ("ARIMA", "c", (0, 0, 0, 0))])
def test_filtered_state_on_seasonal_models(estimator, trend, seasonal):
    """FT8 for a seasonally differenced SARIMAX (like SARIMA's s = 120, here s = 12 for speed)."""
    rng = np.random.default_rng(2021)
    n = 400
    y = 50 + np.sin(np.arange(n) * 2 * np.pi / 12) * 3 + np.cumsum(rng.normal(0, 0.2, n)) + rng.normal(0, 0.5, n)
    spec = {"estimator": estimator, "order": [1, 0, 1], "seasonal_order": list(seasonal), "trend": trend,
            "enforce_stationarity": False, "enforce_invertibility": False}
    train_end = 300
    params = B.fit_state_space(y[:train_end], spec)
    origins = np.array([train_end - 1, 320, 390])
    ours = B.state_space_forecasts(y, origins, 6, spec, params)
    fitted = B.state_space_model(y[:train_end], spec).filter(params)
    for row, t in enumerate(origins):
        reference = fitted.append(y[train_end: t + 1], refit=False) if t >= train_end else fitted
        assert np.allclose(ours[row], reference.forecast(6), rtol=0, atol=1e-8)


def test_ar_recursion_equals_autoreg(real_cfg, y):
    """FT8: AR(5) with the AutoReg coefficients equals AutoReg's own forecast at an origin."""
    from statsmodels.tsa.ar_model import AutoReg
    spec = real_cfg.models.ar
    params = B.fit_ar(y[:768], spec.lags, spec.trend)
    origin = 767
    ours = B.ar_forecasts(y, np.array([origin]), 6, params, spec.lags, spec.trend)[0]
    reference = AutoReg(y[:768], lags=spec.lags, trend=spec.trend, old_names=False).fit().forecast(6)
    assert np.allclose(ours, reference, rtol=0, atol=1e-9)


def test_ma_and_persistence_are_flat(y):
    """FT7, FT8, FT13: the same value for every step."""
    origins = np.array([10, 500])
    ma = B.moving_average(y, origins, 6, 4)
    assert np.allclose(ma[0], np.mean(y[7:11])) and np.allclose(ma[1], np.mean(y[497:501]))
    assert np.ptp(ma, axis=1).max() == 0 and np.ptp(B.persistence(y, origins, 6), axis=1).max() == 0
