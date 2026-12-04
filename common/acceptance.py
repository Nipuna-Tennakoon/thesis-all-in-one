"""The acceptance checks of spec section 12, with the exact check values given there.

The values test the code, not thesis numbers (section 12). A computed value passes when it
equals the spec value after rounding to the 4 decimals the spec gives. The notebooks run
the checks that concern them before they write any shared file, and print each result, so
the executed notebook shows that the check passed (section 13, step 2):

    persistence_forecast.ipynb    AC1, AC1b, AC8
    arima_forecast.ipynb          AC2, AC7, AC8
    every Study A notebook        AC3 (FT3, ME6 targets), AC4, AC8, AC9 (common/study_a.py)
    ar_arima_sampling.ipynb       AC-V2-1 .. AC-V2-4, AC8 (docs/specifications_v2.md)

tests/ runs the same checks on the same functions.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # type hints only
    from common.config import Config
    from common.data import Series, Split
    from common.paths import DataFile

DECIMALS = 4  # the spec gives every check value to 4 decimals

# AC1: persistence, one step, all 1,152 test rows: MSE.
AC1_MSE = 2.4946

# AC1b: persistence with H = 6 on the common origins (FT3, FT4): MSE by h = 1 .. 6.
AC1B_MSE = {
    "test": (2.5055, 5.3564, 7.7177, 9.5290, 11.1217, 12.4707),
    "F1": (3.9454, 7.5168, 9.9636, 11.8647, 13.8219, 15.5557),
    "F2": (2.4857, 4.7880, 6.6032, 7.4643, 8.7199, 9.9706),
    "F3": (3.0812, 5.9625, 8.6208, 10.2847, 11.7908, 12.2902),
    "F4": (2.5842, 4.7170, 5.9490, 6.4583, 7.4744, 8.3956),
    "F5": (3.6733, 6.5416, 9.2720, 11.1705, 11.8218, 12.8673),
}
AC1B_N_ORIGINS = {"test": 1147, "F1": 763, "F2": 763, "F3": 763, "F4": 763, "F5": 763}

# AC2: ARIMA(1,0,5) fitted on development, updated with the test values (no refit), one
# step on all 1,152 test rows: MSE.
AC2_MSE = 2.3913

# AC6: Study B persistence, one step on each decimated test set: MSE by interval (min).
AC6_MSE = {2: 0.3278, 4: 0.7516, 6: 1.0977, 8: 1.5672, 10: 2.2016}

# AC7: ARIMA(1,0,5) with H = 6 from the filtered state on the 1,147 test origins: MSE by h.
AC7_MSE = (2.4017, 4.8464, 6.6455, 7.8391, 8.7822, 9.4894)

# AC-V2-3 (spec v2, V2-SB4): scored one-step pairs per Study B file for AR and ARIMA,
# targets from row 5 (five observed lags) to the last row, i.e. n - 5 pairs per file.
AC_V2_PAIRS = {"train": 5027, "val": 833, 2: 2512, 4: 1254, 6: 834, 8: 625, 10: 499}
# AC-V2-4: the Study A specification that the Study B entries must repeat (V2-SB2).
AC_V2_SAME_AS_STUDY_A = {"ar": ("lags", "trend"),
                         "arima": ("estimator", "order", "trend", "seasonal_order",
                                   "enforce_stationarity", "enforce_invertibility")}


def one_step_test_origins(test_split: Split) -> np.ndarray:
    """AC1, AC2: every test row as a one-step target, i.e. origins t = 4607 .. 5758."""
    return np.arange(test_split.eval_start - 1, test_split.eval_end)


def one_step_mse(y: np.ndarray, origins: np.ndarray, forecast: np.ndarray) -> float:
    """MSE of one-step forecasts y_hat(t+1 | t) (column 0 of `forecast`)."""
    forecast = np.asarray(forecast, dtype="float64")
    if forecast.ndim == 2:
        forecast = forecast[:, 0]
    return float(np.mean((forecast - np.asarray(y, dtype="float64")[np.asarray(origins) + 1]) ** 2))


def check_value(check: str, got: float, expected: float) -> None:
    """Raise AssertionError unless `got` rounds to `expected`; print the result either way."""
    rounded = round(float(got), DECIMALS)
    ok = rounded == expected
    print(f"{check}: {'passed' if ok else 'FAILED'}: {got:.6f} -> {rounded:.4f}, spec {expected:.4f}")
    if not ok:
        raise AssertionError(f"{check} failed: {rounded:.4f} differs from the spec value {expected:.4f}.")


def check_values(check: str, got: Sequence[float], expected: Sequence[float]) -> None:
    """check_value for a sequence, e.g. MSE by h = 1 .. 6."""
    rounded = [round(float(v), DECIMALS) for v in got]
    ok = rounded == list(expected)
    print(f"{check}: {'passed' if ok else 'FAILED'}: {', '.join(f'{v:.4f}' for v in rounded)}")
    if not ok:
        raise AssertionError(f"{check} failed: {rounded} differ from the spec values {list(expected)}.")


def mse_by_h(per_horizon_rows: pd.DataFrame, split: str) -> list[float]:
    """MSE for h = 1 .. H of one split, from metrics.per_horizon rows."""
    rows = per_horizon_rows[per_horizon_rows["split"] == split].sort_values("h")
    return rows["mse"].tolist()


# --- the checks ------------------------------------------------------------------------------

def check_ac1(series: Series, test_split: Split) -> float:
    """AC1: persistence, one step, on all 1,152 test rows gives MSE 2.4946."""
    from common.baselines import persistence
    origins = one_step_test_origins(test_split)
    mse = one_step_mse(series.y, origins, persistence(series.y, origins, 1))
    check_value(f"AC1 (persistence, one step, {origins.size} test rows)", mse, AC1_MSE)
    return mse


def check_ac1b(per_horizon_rows: pd.DataFrame) -> None:
    """AC1b: persistence MSE by h on the common origins, for the test set and each fold.

    `per_horizon_rows` are metrics.per_horizon rows of the persistence forecasts, i.e. the
    values that go into test_metrics.csv and fold_metrics.csv (split = val)."""
    for split, expected in AC1B_MSE.items():
        rows = per_horizon_rows[per_horizon_rows["split"] == split]
        n = set(rows["n_origins"])
        if n != {AC1B_N_ORIGINS[split]}:
            raise AssertionError(f"AC1b failed: {split} has {n} origins, not {AC1B_N_ORIGINS[split]}.")
        check_values(f"AC1b {split:>4} (n = {AC1B_N_ORIGINS[split]})", mse_by_h(per_horizon_rows, split),
                     expected)


def check_ac2(series: Series, test_split: Split, spec: Mapping, params: np.ndarray) -> float:
    """AC2: ARIMA(1,0,5) fitted on development (`params`), updated with the test values
    without refitting, one step on all 1,152 test rows gives MSE 2.3913."""
    from common.baselines import state_space_forecasts
    origins = one_step_test_origins(test_split)
    forecast = state_space_forecasts(series.y, origins, 1, spec, params)
    mse = one_step_mse(series.y, origins, forecast)
    check_value(f"AC2 (ARIMA, one step, {origins.size} test rows)", mse, AC2_MSE)
    return mse


def check_ac7(per_horizon_rows: pd.DataFrame) -> None:
    """AC7: ARIMA(1,0,5) test MSE by h on the 1,147 common test origins (filtered state)."""
    rows = per_horizon_rows[per_horizon_rows["split"] == "test"]
    if set(rows["n_origins"]) != {AC1B_N_ORIGINS["test"]}:
        raise AssertionError(f"AC7 failed: the test set has {set(rows['n_origins'])} origins, not 1147.")
    check_values("AC7 (ARIMA, H = 6, 1147 test origins)", mse_by_h(per_horizon_rows, "test"), AC7_MSE)


def check_ac6(mse_by_interval: Mapping[int, float]) -> None:
    """AC6: Study B persistence, one step within each decimated test set: MSE by interval."""
    if sorted(mse_by_interval) != sorted(AC6_MSE):
        raise AssertionError(f"AC6 failed: intervals {sorted(mse_by_interval)}, expected {sorted(AC6_MSE)}.")
    check_values("AC6 (Study B persistence, MSE at 2/4/6/8/10 min)",
                 [mse_by_interval[k] for k in sorted(AC6_MSE)], [AC6_MSE[k] for k in sorted(AC6_MSE)])


def check_ac8(cfg: Config, file: DataFile) -> None:
    """AC8: the loader picked the local file, because it exists, so Drive was never searched
    or mounted (common.paths.find_data_file calls Drive only when the local file is
    missing); and the file's SHA-256 matches DL3."""
    from common.paths import local_data_path
    local = local_data_path(cfg, file.relative_path)
    if not local.is_file():
        raise AssertionError(f"AC8 needs the local file {local}; it is missing.")
    if file.source != "local" or file.path.resolve() != local.resolve():
        raise AssertionError(f"AC8 failed: {file.relative_path} came from {file.source} ({file.path}) "
                             f"although the local file {local} exists.")
    expected = cfg.paths.data_sha256[file.relative_path]
    if not (file.sha256 == file.expected_sha256 == expected):
        raise AssertionError(f"AC8 failed: SHA-256 {file.sha256} differs from the DL3 value {expected}.")
    print(f"AC8: passed: {file.relative_path} read from the local repo; Drive not used; "
          "SHA-256 matches DL3")


# --- spec v2: AR and ARIMA in Study B (V2-SB6) -------------------------------------------------

def check_ac_v2_1(y: np.ndarray, params: np.ndarray, lags: int, trend: str, first_scored_row: int,
                  y_pred: np.ndarray, label: str) -> None:
    """AC-V2-1: the AR one-step forecasts equal statsmodels AutoReg.predict with the same
    fixed parameters on the same file (max |difference| < 1e-9)."""
    from statsmodels.tsa.ar_model import AutoReg
    y = np.asarray(y, dtype="float64")
    ref = AutoReg(y, lags=lags, trend=trend).predict(np.asarray(params, dtype="float64"),
                                                     start=first_scored_row, end=y.size - 1)
    _check_close("AC-V2-1 (AR = statsmodels AutoReg.predict)", label, y_pred, ref, 1e-9)


def check_ac_v2_2(y: np.ndarray, params: np.ndarray, spec, first_scored_row: int,
                  y_pred: np.ndarray, label: str) -> None:
    """AC-V2-2: the ARIMA one-step forecasts from the filtered state equal statsmodels
    model.filter(params).predict on the same file (max |difference| < 1e-6)."""
    from common.baselines import state_space_model
    y = np.asarray(y, dtype="float64")
    ref = state_space_model(y, spec).filter(np.asarray(params, dtype="float64")).predict(
        start=first_scored_row, end=y.size - 1)
    _check_close("AC-V2-2 (ARIMA = statsmodels filter().predict)", label, y_pred, ref, 1e-6)


def _check_close(check: str, label: str, got, ref, tol: float) -> None:
    got = np.asarray(got, dtype="float64"); ref = np.asarray(ref, dtype="float64")
    if got.shape != ref.shape:
        raise AssertionError(f"{check} failed for {label}: {got.shape} forecasts, statsmodels {ref.shape}.")
    diff = float(np.max(np.abs(got - ref))) if got.size else 0.0
    ok = diff < tol
    print(f"{check}: {'passed' if ok else 'FAILED'} for {label}: max |difference| {diff:.2e} ({got.size} forecasts)")
    if not ok:
        raise AssertionError(f"{check} failed for {label}: max |difference| {diff:.2e} >= {tol:g}.")


def check_ac_v2_3(pairs: Mapping, label: str) -> None:
    """AC-V2-3: the number of scored pairs per file equals the V2-SB4 table."""
    got = {k: int(np.asarray(v[0]).size) for k, v in pairs.items()}
    ok = got == AC_V2_PAIRS
    print(f"AC-V2-3 (scored pairs, {label}): {'passed' if ok else 'FAILED'}: "
          + ", ".join(f"{k} {got.get(k)}" for k in AC_V2_PAIRS))
    if not ok:
        raise AssertionError(f"AC-V2-3 failed for {label}: {got} differs from {AC_V2_PAIRS}.")


def check_ac_v2_4(cfg: Config, models: Sequence[str]) -> None:
    """AC-V2-4: study_b.models.<m>.settings repeat the Study A specification models.<m> (V2-SB2)."""
    for m in models:
        b, a = cfg.study_b.models[m].settings, cfg.models[m]
        diff = [k for k in AC_V2_SAME_AS_STUDY_A[m] if _plain(b[k]) != _plain(a[k])]
        print(f"AC-V2-4 ({m} settings = Study A models.{m}): {'passed' if not diff else 'FAILED'}")
        if diff:
            raise AssertionError(f"AC-V2-4 failed for {m}: {diff} differ from models.{m}.")


def _plain(v):
    return list(v) if isinstance(v, (list, tuple)) else v

