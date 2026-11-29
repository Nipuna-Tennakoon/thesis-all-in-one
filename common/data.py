"""Load the target series and define the Study A splits (spec DA1-DA7, SP1-SP4, SP6).

The raw rows are split first; windows are built afterwards, from row indices (SP6,
common/windows.py). Every split is expressed in row indices of the full 10-min series.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from common.config import Config
from common.paths import DataFile, find_data_file


@dataclass(frozen=True)
class Series:
    """A univariate target series (DA5) and the file it came from (DL3, RP3)."""
    time: pd.DatetimeIndex
    y: np.ndarray          # float64, degrees C
    file: DataFile

    def __len__(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class Split:
    """One Study A evaluation split (SP1-SP4), in row indices of the full series.

    Training rows are 0 .. train_end - 1. The evaluation block is rows
    eval_start .. eval_end (inclusive): the fold's validation block, or the test set.
    """
    name: str        # "F1" .. "F5" (RP1) or "test"
    fold: int | None  # 1 .. 5, or None for the test split
    train_end: int
    eval_start: int
    eval_end: int

    @property
    def n_train(self) -> int:
        return self.train_end

    @property
    def n_eval(self) -> int:
        return self.eval_end - self.eval_start + 1


def load_series(cfg: Config, relative_path: str, target_column: str) -> Series:
    """Load one target column through the DL2 loader (local first, then Drive, DL3 hash).

    DA4: there is no fillna; a missing target value stops the run instead.
    """
    file = find_data_file(cfg, relative_path)
    time_column = cfg.data.time_column
    frame = pd.read_csv(file.path, usecols=[time_column, target_column])
    y = frame[target_column].to_numpy(dtype="float64")
    missing = int(np.isnan(y).sum())
    if missing:
        raise ValueError(f"{relative_path}: {missing} missing values in {target_column!r}. "
                         "The spec expects none and forbids fillna (DA4).")
    time = pd.DatetimeIndex(pd.to_datetime(frame[time_column]), name=time_column)
    return Series(time=time, y=y, file=file)


def load_study_a(cfg: Config) -> Series:
    """spec DA1: the 10-min Study A series, checked for its row count and its 10-min steps."""
    a = cfg.study_a
    series = load_series(cfg, cfg.paths.data_files.study_a, cfg.data.study_a_target)
    if len(series) != a.n_rows:
        raise ValueError(f"Study A has {len(series)} rows; the spec expects {a.n_rows} (DA1).")
    steps = np.diff(series.time.values) / np.timedelta64(1, "m")
    if not (steps == a.step_min).all():
        raise ValueError(f"Study A steps are not all {a.step_min} min (DA1).")
    return series


def study_a_splits(cfg: Config) -> list[Split]:
    """spec SP1-SP4: the five expanding-window folds, then the test split.

    Fold k (SP3) trains on blocks B1..Bk (rows 0 .. 768k - 1) and validates on B(k+1)
    (rows 768k .. 768(k+1) - 1). The test split (SP4) trains on all development rows
    (0 .. 4607) and is scored on rows 4608 .. 5759 (SP1).
    """
    a = cfg.study_a
    block = a.block_rows
    splits = [Split(name=f"F{k}", fold=k, train_end=block * k, eval_start=block * k,
                     eval_end=block * (k + 1) - 1)
              for k in range(1, a.n_folds + 1)]
    splits.append(Split(name="test", fold=None, train_end=a.development_rows,
                        eval_start=a.development_rows, eval_end=a.n_rows - 1))
    return splits


def split_by_name(cfg: Config, name: str) -> Split:
    """One split by its RP1 name ("F1" .. "F5" or "test")."""
    for split in study_a_splits(cfg):
        if split.name == name:
            return split
    raise KeyError(f"No Study A split named {name!r}.")
