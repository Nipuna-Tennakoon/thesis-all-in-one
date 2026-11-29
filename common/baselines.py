"""Persistence and the statistical models, forecast by rolling origin (spec FT7, FT8, FT13, MD3).

Every function takes the full series `y` (degrees C, PP3: raw values) and an array of
origins, and returns forecasts of shape (n_origins, H): column h-1 is y_hat(t+h | t).
A forecast at origin t uses y[0] .. y[t] only (FT1, R0.1).

Parameters are estimated once per fold on the training rows (once on the development rows
for the test set), then kept fixed while the origin moves through the block (FT8):

    params = fit_state_space(y[:split.train_end], cfg.models.arima)
    y_hat = state_space_forecasts(y, origins, H, cfg.models.arima, params)
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np

# Memory flags for the filter pass: keep the filtered state means, drop every covariance,
# gain and forecast history. SARIMA(1,0,5)(1,1,1)_120 has 246 states, so one stored
# covariance history over ~5,000 rows would take about 2.8 GB.
from statsmodels.tsa.statespace.kalman_filter import (
    MEMORY_NO_FILTERED_COV, MEMORY_NO_FORECAST, MEMORY_NO_GAIN, MEMORY_NO_PREDICTED,
    MEMORY_NO_SMOOTHING, MEMORY_NO_STD_FORECAST)

_KEEP_FILTERED_MEAN_ONLY = (MEMORY_NO_FORECAST | MEMORY_NO_PREDICTED | MEMORY_NO_FILTERED_COV
                            | MEMORY_NO_GAIN | MEMORY_NO_SMOOTHING | MEMORY_NO_STD_FORECAST)


def persistence(y: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    """spec FT7: y_hat(t+h | t) = y[t] for every h."""
    origins = np.asarray(origins)
    return np.repeat(np.asarray(y, dtype="float64")[origins][:, None], horizon, axis=1)


def moving_average(y: np.ndarray, origins: np.ndarray, horizon: int, window: int) -> np.ndarray:
    """spec FT8, MD3: y_hat(t+h | t) = mean(y[t-window+1] .. y[t]) for every h (flat, FT13)."""
    origins = np.asarray(origins)
    if origins.size and origins.min() < window - 1:
        raise ValueError(f"Origin {origins.min()} has fewer than {window} observed values.")
    y = np.asarray(y, dtype="float64")
    last = y[origins[:, None] - np.arange(window)[None, :]]
    return np.repeat(last.mean(axis=1)[:, None], horizon, axis=1)


# --- AR (FT8: AutoReg coefficients, AR recursion on the observed lags) ----------------------

def fit_ar(y_train: np.ndarray, lags: int, trend: str) -> np.ndarray:
    """spec FT8, MD3: AutoReg(lags) estimated on the training rows; returns its parameters
    ([const] + [phi_1 .. phi_lags]), as the as-run notebook fitted them."""
    from statsmodels.tsa.ar_model import AutoReg
    # `old_names` is not passed: its value False is the default in statsmodels 0.14 (RP7 pin),
    # and newer versions removed the argument. The fitted model is the same.
    result = AutoReg(np.asarray(y_train, dtype="float64"), lags=lags, trend=trend).fit()
    return np.asarray(result.params, dtype="float64")


def ar_param_names(lags: int, trend: str) -> list[str]:
    """The names of fit_ar's parameters, as AutoReg gives them (y.L1 .. y.Lp)."""
    return (["const"] if trend == "c" else []) + [f"y.L{i}" for i in range(1, lags + 1)]


def ar_forecasts(y: np.ndarray, origins: np.ndarray, horizon: int, params: np.ndarray,
                 lags: int, trend: str) -> np.ndarray:
    """spec FT8, FT13: the AR recursion with fixed parameters.

    Step 1 uses the observed lags y[t] .. y[t-lags+1]; step h uses the forecasts of steps
    1 .. h-1 in place of the unknown values (the conditional mean, recursive by definition).
    """
    origins = np.asarray(origins)
    if origins.size and origins.min() < lags - 1:
        raise ValueError(f"Origin {origins.min()} has fewer than {lags} observed values.")
    params = np.asarray(params, dtype="float64")
    const = params[0] if trend == "c" else 0.0
    phi = params[-lags:]
    history = np.asarray(y, dtype="float64")[origins[:, None] - np.arange(lags)[None, :]]
    out = np.empty((origins.size, horizon))
    for h in range(horizon):
        step = const + history @ phi
        out[:, h] = step
        history = np.column_stack([step, history[:, :-1]])
    return out


# --- ARIMA and SARIMA (FT8: filtered state at t, then H steps of the state equation) --------

def state_space_model(y: np.ndarray, spec: Mapping):
    """The statsmodels model of MD3 for `y`, built exactly as the as-run notebooks did."""
    kwargs = dict(order=tuple(spec["order"]), seasonal_order=tuple(spec["seasonal_order"]),
                  trend=spec["trend"], enforce_stationarity=spec["enforce_stationarity"],
                  enforce_invertibility=spec["enforce_invertibility"])
    y = np.asarray(y, dtype="float64")
    if spec["estimator"] == "ARIMA":
        from statsmodels.tsa.arima.model import ARIMA
        return ARIMA(y, **kwargs)
    if spec["estimator"] == "SARIMAX":
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(y, **kwargs)
    raise ValueError(f"Unknown estimator {spec['estimator']!r}.")


def state_space_param_names(y: np.ndarray, spec: Mapping) -> list[str]:
    """The names of fit_state_space's parameters (e.g. const, ar.L1, ..., sigma2)."""
    return list(state_space_model(y, spec).param_names)


def fit_state_space(y_train: np.ndarray, spec: Mapping) -> np.ndarray:
    """spec FT8: estimate the parameters once on the training rows (as run: `.fit()`
    with the estimator's defaults; SARIMAX with disp=False). Returns the parameters only,
    so no large filter output is kept."""
    model = state_space_model(y_train, spec)
    if spec["estimator"] == "SARIMAX":
        params = model.fit(disp=False, return_params=True)
    else:
        params = model.fit(return_params=True)
    return np.asarray(params, dtype="float64")


def state_space_forecasts(y: np.ndarray, origins: np.ndarray, horizon: int, spec: Mapping,
                          params: np.ndarray) -> np.ndarray:
    """spec FT8: forecasts from the filtered state at each origin, with fixed parameters.

    One Kalman-filter pass over y[0] .. y[max origin] gives the filtered state a(t|t) at
    every origin; then a(t+h|t) = T a(t+h-1|t) + c and y_hat(t+h|t) = Z a(t+h|t) + d.
    This equals `append(..., refit=False)` followed by `forecast(H)` at each origin (the
    spec's check of 2026-11-28; tests/test_baselines.py repeats it).
    """
    origins = np.asarray(origins)
    model = state_space_model(np.asarray(y, dtype="float64")[: origins.max() + 1], spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # e.g. non-invertible starting values; params are fixed
        filtered = model.filter(np.asarray(params, dtype="float64"), return_ssm=True,
                                conserve_memory=_KEEP_FILTERED_MEAN_ONLY).filtered_state
    ssm = model.ssm
    transition = _time_invariant(ssm["transition"], 2, "transition")
    state_intercept = _time_invariant(ssm["state_intercept"], 1, "state_intercept")
    design = _time_invariant(ssm["design"], 2, "design")
    obs_intercept = _time_invariant(ssm["obs_intercept"], 1, "obs_intercept")

    state = filtered[:, origins]
    out = np.empty((origins.size, horizon))
    for h in range(horizon):
        state = transition @ state + state_intercept[:, None]
        out[:, h] = (design @ state)[0] + obs_intercept[0]
    return out


def _time_invariant(matrix: np.ndarray, ndim: int, name: str) -> np.ndarray:
    """A state-space matrix that does not change over time (a constant trend at most)."""
    matrix = np.asarray(matrix)
    if matrix.ndim == ndim:
        return matrix
    if matrix.ndim == ndim + 1 and np.allclose(matrix, matrix[..., :1]):
        return matrix[..., 0]
    raise ValueError(f"The {name} matrix changes over time; only constant trends are supported.")
