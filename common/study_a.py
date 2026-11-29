"""One Study A notebook run: rolling-origin forecasts on every split, then the outputs and
their checks (spec FT1-FT5, FT8, ME6, SP3, SP4, TR3, TR5, RP1, RP3, MT1-MT4, AC3, AC4, AC9,
DL6).

A notebook gives its model as two functions and calls:

    forecasts = rolling_origin(cfg, series, run, predict, fit=fit)
    outputs = save_outputs(cfg, run, series, forecasts)
    print_summary(cfg, outputs)

fit(y_train, split) -> state
    Estimates the model on the training rows only, y[0] .. y[train_end - 1]: once per fold
    (SP3) and once on the development rows for the test set (SP4, FT8). The seeds are set
    again before every call (TR3). Models without fitted parameters pass fit=None.
predict(state, y, origins) -> array of shape (n_origins, H)
    The forecasts y_hat(t+1 | t) .. y_hat(t+H | t) in degrees C at every origin t, from
    y[0] .. y[t] only (FT1). `y` ends at the last origin of the call, so no later row is
    available to the model.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from common import io, metrics
from common.data import Series, Split, study_a_splits
from common.windows import check_targets_inside, eval_origins, target_windows, train_metric_origins

if TYPE_CHECKING:  # type hints only
    from common.config import Config

Fit = Callable[[np.ndarray, Split], Any]
Predict = Callable[[Any, np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Forecasts:
    """The forecasts of one model on every split (RP1 columns, degrees C)."""
    evaluation: pd.DataFrame          # RP1: validation blocks F1 .. F5 and the test set (saved)
    training: pd.DataFrame | None     # ME6: in-sample forecasts on F1 .. F5 (not saved)
    states: dict[str, Any]            # what `fit` returned, per split (e.g. the parameters)
    run_id: str = ""                  # RP3: the run that made them (checked when saving)


@dataclass
class Outputs:
    """What one run wrote."""
    forecasts_file: Path
    test_rows: pd.DataFrame           # this model's rows of test_metrics.csv
    fold_rows: pd.DataFrame           # this model's rows of fold_metrics.csv
    manifest: Path
    drive_copies: list[Path]


def rolling_origin(cfg: Config, series: Series, run: io.Run, predict: Predict,
                   fit: Fit | None = None, train_error: bool = True) -> Forecasts:
    """spec FT1-FT4, FT8, ME6: fit once per split, then forecast every origin of the split.

    Validation and test origins are t = s-1 .. e-H of each block (FT3: every target inside
    the block; FT4: the same origins for every model). With `train_error`, the folds also get
    the in-sample training forecasts of ME6 at t = 239 .. n_train-1-H, made by the same
    fitted model; foundation models have none (train_error=False).
    """
    a = cfg.study_a
    horizon = a.horizon
    evaluation, training, states = [], [], {}
    for split in study_a_splits(cfg):
        origins = eval_origins(split, horizon)                                       # FT3, FT4
        check_targets_inside(origins, horizon, split.eval_start, split.eval_end + 1)  # FT3
        t_origins = np.empty(0, dtype=origins.dtype)
        if train_error and split.fold is not None:                                   # ME6
            t_origins = train_metric_origins(split.n_train, horizon, a.train_metric_start_row)
            check_targets_inside(t_origins, horizon, a.train_metric_start_row, split.train_end)  # AC3

        state = None
        if fit is not None:
            io.set_seeds(a.seed)                                                     # TR3, TR4
            with run.timer(f"fit {split.name}"), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("default")
                state = fit(series.y[: split.train_end].copy(), split)              # training rows only
            _log_fit_warnings(run, split.name, caught)
        states[split.name] = state

        # One call for the training and the evaluation origins (one filter pass for the
        # state-space models). Every forecast still uses only the rows up to its origin.
        every = np.concatenate([t_origins, origins])
        with run.timer(f"forecast {split.name}"):
            y_hat = np.asarray(predict(state, series.y[: every.max() + 1].copy(), every), dtype="float64")
        if y_hat.shape != (every.size, horizon) or not np.isfinite(y_hat).all():
            raise ValueError(f"{split.name}: predict returned shape {y_hat.shape} (expected "
                             f"{(every.size, horizon)}) or values that are not finite.")
        k = t_origins.size
        evaluation.append(io.forecast_frame(cfg, run.model, split.name, origins, series.time,
                                            target_windows(series.y, origins, horizon), y_hat[k:]))
        if k:
            training.append(io.forecast_frame(cfg, run.model, split.name, t_origins, series.time,
                                              target_windows(series.y, t_origins, horizon), y_hat[:k]))
        print(f"{split.name}: train rows 0-{split.train_end - 1}, {origins.size} origins "
              f"{origins.min()}-{origins.max()}" + (f", {k} training origins" if k else ""))

    test_origins = eval_origins(study_a_splits(cfg)[-1], horizon).size
    run.note(inference_s_per_origin=run.timings_s["forecast test"] / test_origins)    # TR5
    return Forecasts(evaluation=pd.concat(evaluation, ignore_index=True),
                     training=pd.concat(training, ignore_index=True) if training else None,
                     states=states, run_id=run.run_id)


def _log_fit_warnings(run: io.Run, split: str, caught: list[warnings.WarningMessage]) -> None:
    """spec TR5, MD6: print the warnings of one fit (e.g. a convergence warning) and keep
    them in the manifest, so a fit that did not converge is on record."""
    messages = list(dict.fromkeys(f"{w.category.__name__}: {w.message}" for w in caught))
    for message in messages:
        print(f"{split} fit: {message}")
    if messages:
        run.notes.setdefault("fit_warnings", {})[split] = messages


def check_same_run(run: io.Run, made_by: str, models: set[str] | None = None) -> None:
    """spec RP3: outputs are saved only under the run that made them.

    In a notebook, `run` can be replaced after training, e.g. by running another model's setup
    cell in the same session. Saving would then file one model's results under another
    model's name, so this stops before anything is written.
    """
    if (made_by and made_by != run.run_id) or (models is not None and models != {run.model}):
        made = f"run {made_by!r}" if made_by else f"model(s) {sorted(models or ())}"
        raise RuntimeError(
            f"These results were made by {made}, but `run` is now {run.run_id!r} (model "
            f"{run.model!r}): `run` was replaced after training, probably by a cell of another "
            "notebook run in this session. Nothing was saved. Restart the session and run this "
            "notebook from the top on its own (RP5).")


def save_outputs(cfg: Config, run: io.Run, series: Series, forecasts: Forecasts,
                 extra_files: Sequence[Path] = (), export: bool = True) -> Outputs:
    """spec RP1, MT1-MT4, RP3, DL6, AC4, AC9: write this run's outputs and check them.

    1. AC4: the forecast keys equal the common origin set (FT4).
    2. RP1: the validation and test forecasts -> results/forecasts/studyA/<model>.csv.gz.
    3. MT3, MT2: fold_metrics.csv (split = val from the saved forecasts, split = train from
       the in-sample forecasts), then MT1: test_metrics.csv, both updated by key.
    4. AC9: the stored rows equal the values recomputed from the forecasts.
    5. RP3: the run manifest; DL6: the Drive copy (in Colab only) of these files and of
       `extra_files` (e.g. the final model files, MO1).
    """
    model = run.model
    check_same_run(run, forecasts.run_id, set(forecasts.evaluation["model"]))        # RP3
    metrics.check_origin_set(forecasts.evaluation, cfg, series.time)                 # AC4, FT4
    print(f"AC4: passed: {forecasts.evaluation['origin_time'].nunique()} origins x "
          f"{cfg.study_a.horizon} steps, the common origin set (FT3, FT4)")
    fold_rows = metrics.fold_metrics_rows(forecasts.evaluation, forecasts.training, cfg, run.fields)
    test_rows = metrics.test_metrics_rows(forecasts.evaluation, cfg, run.fields)    # MT4
    forecasts_file = io.save_forecasts(cfg, model, forecasts.evaluation)             # RP1
    io.write_fold_metrics(cfg, fold_rows)                                             # MT3
    io.write_test_metrics(cfg, test_rows)                                             # MT1, MT2
    stored_test, stored_fold = check_ac9(cfg, run, forecasts.training)               # AC9
    manifest = run.write_manifest()                                                   # RP3
    from common.paths import metrics_file
    written = [forecasts_file, metrics_file(cfg, "fold"), metrics_file(cfg, "test"), manifest,
               *map(Path, extra_files)]
    for path in written:
        print(f"written: {path}")
    copies = io.export_to_drive(cfg, written, run) if export else []                 # DL6
    return Outputs(forecasts_file, stored_test, stored_fold, manifest, copies)


def check_ac9(cfg: Config, run: io.Run, training: pd.DataFrame | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """spec AC9, MT4: this model's rows in test_metrics.csv and fold_metrics.csv equal the
    values recomputed from the forecasts: the saved forecast file for the test and
    validation rows, the in-memory training forecasts for the split = train rows (they are
    not saved, user decision 2026-11-29). Returns the stored rows."""
    from common.paths import metrics_file
    saved = io.read_forecasts(cfg, run.model)
    stored_test = _own_rows(io.read_table(metrics_file(cfg, "test"), io.STUDY_A_TEST), run)
    stored_fold = _own_rows(io.read_table(metrics_file(cfg, "fold"), io.FOLD), run)
    metrics.recompute_check(stored_test, metrics.test_metrics_rows(saved, cfg, run.fields),
                            ("model", "h"))
    metrics.recompute_check(stored_fold, metrics.fold_metrics_rows(saved, training, cfg, run.fields),
                            ("model", "fold", "h", "split"))
    print(f"AC9: passed: {len(stored_test)} test rows and {len(stored_fold)} fold rows equal the "
          "values recomputed from the forecasts")
    return stored_test, stored_fold


def _own_rows(table: pd.DataFrame, run: io.Run) -> pd.DataFrame:
    rows = table[table["model"] == run.model].reset_index(drop=True)
    if rows.empty or set(rows["run_id"]) != {run.run_id}:
        raise AssertionError(f"The rows of {run.model!r} do not all come from this run "
                             f"{run.run_id} (found {sorted(set(rows['run_id']))}) (MT2, AC9).")
    return rows


# --- summary for the notebook output ---------------------------------------------------------

def summary_tables(cfg: Config, outputs: Outputs) -> dict[str, pd.DataFrame]:
    """The run's numbers as tables: test metrics by h (ME1) with their mean over h (ME2), and
    the fold mean +- sd (ME4) of the training and validation metrics by h."""
    test = outputs.test_rows.sort_values("h")[["h", "lead_min", "n_origins", "mse", "rmse", "mae"]]
    mean = pd.DataFrame([{"h": "mean 1-6", "lead_min": "", "n_origins": "",
                          **test[list(metrics.METRIC_COLUMNS)].mean().to_dict()}])
    folds = metrics.cv_summary(outputs.fold_rows)
    folds = folds[["split", "h", "mse_mean", "mse_std", "mae_mean", "mae_std", "mse_count"]]
    folds = folds.rename(columns={"mse_count": "n_folds"}).sort_values(["split", "h"])  # train, then val
    return {"test": pd.concat([test, mean], ignore_index=True), "folds": folds.reset_index(drop=True)}


def print_summary(cfg: Config, outputs: Outputs, run: io.Run | None = None) -> None:
    """Print the summary tables (4 decimals) and, with `run`, the timings in seconds (TR5)."""
    tables = summary_tables(cfg, outputs)
    model = outputs.test_rows["model"].iloc[0]
    fmt = {"float_format": lambda v: f"{v:.4f}", "index": False}
    print(f"{cfg.models[model].name}: test set, by horizon step h (ME1, ME2)")
    print(tables["test"].to_string(**fmt))
    print(f"\n{cfg.models[model].name}: folds F1-F5, mean and sd over the folds (ME4, ME6)")
    print(tables["folds"].to_string(**fmt))
    if run is not None:
        print("\nTimings (s, TR5): " + ", ".join(f"{k} {v:.3f}" for k, v in run.timings_s.items()))
        if "inference_s_per_origin" in run.notes:
            print(f"Inference time per test origin (TR5): {run.notes['inference_s_per_origin'] * 1e6:.1f} µs")
