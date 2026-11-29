"""Forecast origins and input/target windows (spec FT1-FT5, FT10, ME6, AC3).

An origin t is the row of the last observed value a forecast may use. At origin t a model
forecasts rows t+1 .. t+H from rows up to t only (FT1); a windowed model sees the L inputs
y[t-L+1] .. y[t]. Windows are built from row indices after the raw rows have been split
(SP6), so inputs may reach back into earlier rows (FT2) but targets never cross a split.
"""
from __future__ import annotations

import numpy as np

from common.data import Split


def eval_origins(split: Split, horizon: int) -> np.ndarray:
    """spec FT1, FT3, FT4: t = s-1 .. e-H for an evaluation block s .. e.

    Every target lies inside the block, and every model is scored on these same origins:
    763 per 768-row validation block and 1,147 on the test set for H = 6 (FT10).
    """
    return np.arange(split.eval_start - 1, split.eval_end - horizon + 1)


def train_origins(n_train: int, lookback: int, horizon: int) -> np.ndarray:
    """spec FT5: training samples t = L-1 .. n_train-1-H, so n_train - L - H + 1 samples.

    Every input and every target lies inside the training rows; no validation value is
    ever a training target.
    """
    return np.arange(lookback - 1, n_train - horizon)


def train_metric_origins(n_train: int, horizon: int, start_row: int) -> np.ndarray:
    """spec ME6: in-sample rolling origins for the training error, t = start_row-1 .. n_train-1-H.

    The first `start_row` rows (240: two seasonal periods) are never a target, for every model.
    """
    return np.arange(start_row - 1, n_train - horizon)


def input_windows(y: np.ndarray, origins: np.ndarray, lookback: int) -> np.ndarray:
    """Inputs y[t-L+1] .. y[t] for each origin t, shape (n_origins, L)."""
    origins = np.asarray(origins)
    if origins.size and origins.min() < lookback - 1:
        raise ValueError(f"Origin {origins.min()} has fewer than L = {lookback} rows of history.")
    return y[origins[:, None] + np.arange(-lookback + 1, 1)[None, :]]


def target_windows(y: np.ndarray, origins: np.ndarray, horizon: int) -> np.ndarray:
    """Targets y[t+1] .. y[t+H] for each origin t, shape (n_origins, H)."""
    origins = np.asarray(origins)
    if origins.size and origins.max() + horizon >= len(y):
        raise ValueError(f"Origin {origins.max()} needs rows beyond the end of the series.")
    return y[origins[:, None] + np.arange(1, horizon + 1)[None, :]]


def check_targets_inside(origins: np.ndarray, horizon: int, first_row: int, end_row: int) -> None:
    """spec AC3, FT3, FT5: every target row t+1 .. t+H lies in first_row .. end_row - 1.

    For training samples, end_row is the first validation (or test) row, so no training
    target index is >= that row.
    """
    origins = np.asarray(origins)
    if origins.size == 0:
        raise ValueError("No origins.")
    first, last = int(origins.min()) + 1, int(origins.max()) + horizon
    if first < first_row or last >= end_row:
        raise AssertionError(f"Targets span rows {first}..{last}, outside {first_row}..{end_row - 1} "
                             "(AC3, FT3, FT5).")
