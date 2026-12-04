"""Study B, the sampling-interval study (spec section 10): data and outputs of the sampling
notebooks (SS0b, SS1, SS5, DA2, DA4, DL1-DL3, DL6, MT1, MT1b, MT2).

The method of each sampling notebook stays exactly as run (SS0, SS0b); this module only
replaces how the data is found and where the metrics are written:

    run = io.start_run(cfg, "lstm", study="B")            # RP3; the model's section of study_b
    data = load_splits(cfg)                               # DL1-DL3: local data/ first, SHA-256 checked
    data.train.y, data.val.y, data.test[4].y              # degrees C; test keyed by interval (min)
    ... train and predict as run ...
    save_outputs(cfg, run, test={2: (y_true, y_pred), 4: ...},
                 fit={"train": (y_true, y_pred), "val": (y_true, y_pred)})

Nothing is written into the Drive `sampling/` data folder any more (DL6, RV13): the rows go
to results/sampling_test_metrics.csv and results/sampling_fit_metrics.csv, replacing only
this model's rows (MT2), and in Colab they are also copied to the Drive results folder.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from common import io
from common.data import Series, load_series

if TYPE_CHECKING:  # type hints only
    from common.config import Config

# The `source` column (MT2): how a row came about.
SOURCE_AS_RUN = "as-run"   # copied from the saved outputs of a notebook that is not re-run (CL3)
SOURCE_RERUN = "rerun"     # a sampling notebook executed again (SS5)
SOURCE_NEW = "new"         # a notebook added in this round (SS1: persistence)


@dataclass(frozen=True)
class Splits:
    """The Study B split files (DA2, SP5)."""
    train: Series
    val: Series
    test: dict[int, Series]   # sampling interval in minutes -> test set


def load_splits(cfg: Config) -> Splits:
    """spec DA2, DL1-DL3, DA4: the 2-min train and validation files and the test file of every
    interval, through the shared loader. DA4: a missing value stops the run (no fillna)."""
    files = cfg.paths.data_files.study_b
    target = cfg.data.study_b_target
    return Splits(train=load_series(cfg, files.train, target),
                  val=load_series(cfg, files.val, target),
                  test={int(k): load_series(cfg, path, target) for k, path in files.test.items()})


def error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MSE, RMSE, MAE (degrees C) and R2, as the sampling notebooks report them."""
    y_true = np.asarray(y_true, dtype="float64").reshape(-1)
    y_pred = np.asarray(y_pred, dtype="float64").reshape(-1)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError(f"y_true {y_true.shape} and y_pred {y_pred.shape} must have the same, "
                         "non-zero length.")
    if not np.isfinite(y_pred).all():
        raise ValueError("Forecasts that are not finite.")
    error = y_pred - y_true
    mse = float(np.mean(error ** 2))
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - float(np.sum(error ** 2)) / total if total > 0 else float("nan")
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(error))), "r2": r2}


Pairs = Mapping  # interval or split -> (y_true, y_pred)


def test_rows(cfg: Config, run: io.Run, results: Pairs, source: str) -> pd.DataFrame:
    """spec MT2: sampling_test_metrics.csv rows, one per interval. n_rows = scored pairs."""
    family = cfg.study_b.models[run.model].family
    rows = []
    for interval, (y_true, y_pred) in sorted(results.items()):
        rows.append({"model": run.model, "family": family, "interval_min": int(interval),
                     "n_rows": int(np.asarray(y_true).size), **error_metrics(y_true, y_pred),
                     "source": source, "run_id": run.run_id, "timestamp_utc": run.timestamp_utc})
    return pd.DataFrame(rows)


def fit_rows(cfg: Config, run: io.Run, results: Pairs, source: str) -> pd.DataFrame:
    """spec MT1b: sampling_fit_metrics.csv rows (split = train | val), as Table 6.3."""
    family = cfg.study_b.models[run.model].family
    rows = []
    for split, (y_true, y_pred) in results.items():
        if split not in ("train", "val"):
            raise ValueError(f"Unknown split {split!r}; MT1b has train and val.")
        metrics = error_metrics(y_true, y_pred)
        rows.append({"model": run.model, "family": family, "split": split,
                     "n_rows": int(np.asarray(y_true).size), "mse": metrics["mse"],
                     "rmse": metrics["rmse"], "mae": metrics["mae"], "source": source,
                     "run_id": run.run_id})
    return pd.DataFrame(rows)


def save_outputs(cfg: Config, run: io.Run, test: Pairs, fit: Pairs | None = None,
                 source: str = SOURCE_RERUN, extra_files: Sequence[Path] = (),
                 export: bool = True) -> dict[str, pd.DataFrame]:
    """spec MT1, MT1b, MT2, RP3, DL6: write this model's rows, the manifest and the Drive copy.

    The fit rows (Table 6.3) are written first and the test rows (Table 6.4) last (MT1).
    Returns this model's rows as written.
    """
    from common.paths import metrics_file
    written = []
    out = {}
    if fit is not None:
        rows = fit_rows(cfg, run, fit, source)
        io.write_sampling_fit_metrics(cfg, rows)
        out["fit"] = rows
        written.append(metrics_file(cfg, "sampling_fit"))
    rows = test_rows(cfg, run, test, source)
    io.write_sampling_test_metrics(cfg, rows)                      # MT1: the last metric write
    out["test"] = rows
    written.append(metrics_file(cfg, "sampling_test"))
    written.append(run.write_manifest())                           # RP3
    written += [Path(p) for p in extra_files]
    for path in written:
        print(f"written: {path}")
    if export:
        io.export_to_drive(cfg, written, run)                      # DL6
    return out


def _scored_origins(n: int, first_scored_row: int) -> np.ndarray:
    """spec V2-SB4: forecast origins t = first_scored_row - 1 .. n - 2, i.e. targets
    first_scored_row .. n - 1 of one file (n - first_scored_row pairs)."""
    if not 1 <= first_scored_row < n:
        raise ValueError(f"first_scored_row {first_scored_row} is outside a file of {n} rows.")
    return np.arange(first_scored_row - 1, n - 1)


def one_step_ar(y: np.ndarray, params: np.ndarray, lags: int, trend: str,
                first_scored_row: int) -> tuple[np.ndarray, np.ndarray]:
    """spec V2-SB4: one-step AR forecasts inside one file with fixed coefficients (the AR
    recursion of common.baselines with h = 1). Returns (y_true, y_pred) for the scored rows."""
    from common import baselines
    if first_scored_row < lags:
        raise ValueError(f"first_scored_row {first_scored_row} < lags {lags}: too few observed lags.")
    y = np.asarray(y, dtype="float64")
    origins = _scored_origins(y.size, first_scored_row)
    pred = baselines.ar_forecasts(y, origins, 1, params, lags, trend)[:, 0]
    return y[origins + 1], pred


def one_step_state_space(y: np.ndarray, params: np.ndarray, spec: Mapping,
                         first_scored_row: int) -> tuple[np.ndarray, np.ndarray]:
    """spec V2-SB4: one-step ARIMA forecasts inside one file: one Kalman-filter pass with the
    fixed parameters, forecast from the filtered state at each origin (v1 FT8 with h = 1)."""
    from common import baselines
    y = np.asarray(y, dtype="float64")
    origins = _scored_origins(y.size, first_scored_row)
    pred = baselines.state_space_forecasts(y, origins, 1, spec, params)[:, 0]
    return y[origins + 1], pred


def print_rows(out: Mapping[str, pd.DataFrame]) -> None:
    """Print the written rows (4 decimals)."""
    fmt = {"float_format": lambda v: f"{v:.4f}", "index": False}
    if "fit" in out:
        print(out["fit"][["split", "n_rows", "mse", "rmse", "mae"]].to_string(**fmt))
    print(out["test"][["interval_min", "n_rows", "mse", "rmse", "mae", "r2"]].to_string(**fmt))
