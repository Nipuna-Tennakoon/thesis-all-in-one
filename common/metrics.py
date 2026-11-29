"""Error metrics per horizon, computed only from forecast tables (spec ME1-ME4, MT2-MT4).

Every metric CSV row is computed here from a forecast table in the RP1 columns
study, model, seed, split, origin_time, h, lead_min, y_true, y_pred (degrees C), so the CSVs
and the forecast files can never disagree (MT4, AC9). The validation and test forecasts are
saved (RP1); the in-sample training forecasts of ME6 are not (user decision 2026-11-29), so
the split = train rows of fold_metrics.csv are checked against the in-memory table instead.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from common.config import Config

METRIC_COLUMNS = ("mse", "rmse", "mae")


def error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """spec ME1: MSE (degrees C squared), RMSE and MAE (degrees C)."""
    error = np.asarray(y_pred, dtype="float64") - np.asarray(y_true, dtype="float64")
    if error.size == 0 or np.isnan(error).any():
        raise ValueError("Empty forecasts, or missing values among them.")
    mse = float(np.mean(error ** 2))
    return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.mean(np.abs(error)))}


def per_horizon(forecasts: pd.DataFrame) -> pd.DataFrame:
    """spec ME1: one row per (model, split, h) with n_origins, lead_min, mse, rmse, mae."""
    rows = []
    for (model, split, h), group in forecasts.groupby(["model", "split", "h"], sort=True):
        rows.append({"model": model, "split": split, "h": int(h),
                     "lead_min": int(group["lead_min"].iloc[0]), "n_origins": len(group),
                     **error_metrics(group["y_true"], group["y_pred"])})
    return pd.DataFrame(rows)


def mean_over_h(table: pd.DataFrame, by: tuple[str, ...] = ("model", "split")) -> pd.DataFrame:
    """spec ME2: the mean of each metric over h = 1 .. H."""
    return table.groupby(list(by), sort=True)[list(METRIC_COLUMNS)].mean().reset_index()


def skill_vs_reference(table: pd.DataFrame, reference: str) -> pd.DataFrame:
    """spec ME3: SS_h = 1 - MSE_h(model) / MSE_h(reference), in percent, per (split, h)."""
    ref = table[table["model"] == reference].set_index(["split", "h"])["mse"]
    if ref.empty:
        raise ValueError(f"No rows for the reference model {reference!r}.")
    out = table[["model", "split", "h", "mse"]].copy()
    out["skill_pct"] = 100.0 * (1.0 - out["mse"] / ref.reindex(
        pd.MultiIndex.from_frame(out[["split", "h"]])).to_numpy())
    return out


def cv_summary(fold_rows: pd.DataFrame) -> pd.DataFrame:
    """spec ME4: mean and sample standard deviation (ddof = 1, as in Tables 6.1/6.2) over the
    folds, per (model, split, h), from fold_metrics.csv rows."""
    grouped = fold_rows.groupby(["model", "family", "split", "h"], sort=True)
    summary = grouped[list(METRIC_COLUMNS)].agg(["mean", "std", "count"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


# --- rows for the shared CSVs (MT2, MT3) -----------------------------------------------------

def test_metrics_rows(forecasts: pd.DataFrame, cfg: Config, run: Mapping) -> pd.DataFrame:
    """spec MT2: test_metrics.csv rows (one per model and h) from the test-split forecasts.

    `run` holds run_id, timestamp_utc, config_sha256 and commit (common.io.Run.fields).
    """
    test = forecasts[forecasts["split"] == "test"]
    if test.empty:
        raise ValueError("No test-split forecasts.")
    table = per_horizon(test)
    table.insert(0, "study", test["study"].iloc[0])
    table.insert(2, "family", [cfg.models[m].family for m in table["model"]])
    for key in ("run_id", "timestamp_utc", "config_sha256", "commit"):
        table[key] = run[key]
    return table.drop(columns="split")


def fold_metrics_rows(eval_forecasts: pd.DataFrame, train_forecasts: pd.DataFrame | None,
                      cfg: Config, run: Mapping) -> pd.DataFrame:
    """spec MT3, ME6: fold_metrics.csv rows (model, fold, h, split = train | val).

    Validation rows come from the fold splits F1 .. F5 of the forecast table; training rows
    from the in-sample training forecasts (ME6, in the same columns, split = the fold's name;
    kept in memory only). Foundation models have no training error, so `train_forecasts` may
    be None for them.
    """
    parts = [(eval_forecasts[eval_forecasts["split"].str.fullmatch(r"F\d+")], "val")]
    if train_forecasts is not None:
        parts.append((train_forecasts, "train"))
    rows = []
    for frame, split in parts:
        if frame.empty:
            raise ValueError(f"No fold forecasts for the {split} rows.")
        for _, r in per_horizon(frame).iterrows():
            rows.append({"model": r["model"], "family": cfg.models[r["model"]].family,
                         "fold": int(str(r["split"])[1:]), "h": int(r["h"]), "split": split,
                         "mse": r["mse"], "rmse": r["rmse"], "mae": r["mae"],
                         "run_id": run["run_id"]})
    return pd.DataFrame(rows)


# --- acceptance checks (AC4, AC9) ------------------------------------------------------------

def expected_keys(cfg: Config, time_index: pd.DatetimeIndex) -> set[tuple[str, str, int]]:
    """spec FT3, FT4: the (split, origin_time, h) keys every model must have: the common
    origins t = s-1 .. e-H of each validation block and of the test set, for h = 1 .. H."""
    from common.data import study_a_splits
    from common.io import TIME_FORMAT
    from common.windows import eval_origins
    horizon = cfg.study_a.horizon
    keys = set()
    for split in study_a_splits(cfg):
        times = time_index[eval_origins(split, horizon)].strftime(TIME_FORMAT)
        keys.update((split.name, t, h) for t in times for h in range(1, horizon + 1))
    return keys


def check_origin_set(forecasts: pd.DataFrame, cfg: Config, time_index: pd.DatetimeIndex) -> None:
    """spec AC4, FT4: one model's forecast keys equal the common origin set exactly.

    Every notebook checks its own model, so all 16 models have identical keys; the analysis
    notebooks check the models against each other again (PL3, check_common_origins)."""
    found = list(zip(forecasts["split"].astype(str), forecasts["origin_time"].astype(str),
                     forecasts["h"].astype(int)))
    if len(found) != len(set(found)):
        raise AssertionError("The forecasts repeat a (split, origin_time, h) key (AC4).")
    expected = expected_keys(cfg, time_index)
    missing, extra = expected - set(found), set(found) - expected
    if missing or extra:
        raise AssertionError(f"The forecast keys differ from the common origin set (AC4, FT4): "
                             f"{len(missing)} missing, e.g. {sorted(missing)[:3]}; "
                             f"{len(extra)} extra, e.g. {sorted(extra)[:3]}.")


def check_common_origins(forecasts_by_model: Mapping[str, pd.DataFrame]) -> None:
    """spec AC4, FT4: every model has identical (split, origin_time, h) keys."""
    keys = {}
    for model, frame in forecasts_by_model.items():
        keys[model] = set(map(tuple, frame[["split", "origin_time", "h"]].astype(str).to_numpy()))
    reference_model, reference = next(iter(keys.items()))
    different = [m for m, k in keys.items() if k != reference]
    if different:
        raise AssertionError(f"Forecast keys differ from {reference_model!r} for {different} (AC4, FT4).")


def recompute_check(stored: pd.DataFrame, recomputed: pd.DataFrame, key: tuple[str, ...],
                    rtol: float = 1e-9) -> None:
    """spec AC9, MT4: stored metric rows equal the values recomputed from the forecasts."""
    merged = stored.merge(recomputed, on=list(key), how="outer", suffixes=("_stored", "_new"),
                          indicator=True)
    unmatched = merged[merged["_merge"] != "both"]
    if not unmatched.empty:
        raise AssertionError(f"Rows present on one side only (AC9):\n{unmatched[list(key)]}")
    for metric in METRIC_COLUMNS:
        a, b = merged[f"{metric}_stored"].to_numpy(float), merged[f"{metric}_new"].to_numpy(float)
        bad = ~np.isclose(a, b, rtol=rtol, atol=0.0)
        if bad.any():
            raise AssertionError(f"{metric} differs from the forecasts in {bad.sum()} rows (AC9):\n"
                                 f"{merged.loc[bad, list(key)]}")
