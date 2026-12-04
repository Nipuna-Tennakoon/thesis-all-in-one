"""Outputs of a run: metric CSVs, forecasts, run manifest, Drive copy (spec MT1-MT3, MT1b,
RP1, RP3, RP7, TR3, TR5, CF5, DL6).

Shared metric CSVs: a notebook replaces only its own rows, identified by the file's key
columns; every other row is kept (MT2: update, not overwrite). The new file is written to a
temporary file in the same folder and then renamed over the old one, so a crash cannot leave
a half-written file. A lock file stops two processes on one machine from updating the same
CSV at once.

A Study A notebook, in outline (common/study_a.py strings these steps together):

    run = start_run(cfg, "lstm")                    # run_id, commit, config hash (RP3, CF5)
    set_seeds(cfg.study_a.seed)                     # before every fit (TR3)
    with run.timer("fit F1"): ...                   # training time (TR5)
    save_forecasts(cfg, "lstm", frame)              # RP1: validation and test forecasts
    write_test_metrics(cfg, metrics.test_metrics_rows(frame, cfg, run.fields))   # MT1, MT2, MT4
    run.write_manifest()                            # RP3
    export_to_drive(cfg, [...], run)                # DL6, in Colab only
"""
from __future__ import annotations

import contextlib
import gzip
import importlib.metadata
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import TextIOWrapper  # the standard library's io (this module is common.io)
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:  # type hints only
    from common.config import Config
    from common.paths import DataFile


@dataclass(frozen=True)
class Table:
    """A shared CSV: its column order, the key columns that identify a notebook's rows,
    and the columns that are always read as text (so that e.g. an all-digit commit hash
    keeps its leading zeros)."""
    name: str
    columns: tuple[str, ...]
    key: tuple[str, ...]
    text_columns: tuple[str, ...]


# spec MT2: Study A test metrics, keyed by model and h.
STUDY_A_TEST = Table(
    name="Study A test metrics",
    columns=("study", "model", "family", "h", "lead_min", "n_origins", "mse", "rmse", "mae",
             "run_id", "timestamp_utc", "config_sha256", "commit"),
    key=("model", "h"),
    text_columns=("study", "model", "family", "run_id", "timestamp_utc", "config_sha256", "commit"))

# spec MT3: Study A per-fold training and validation metrics ("in the same way" as MT2).
FOLD = Table(
    name="Study A fold metrics",
    columns=("model", "family", "fold", "h", "split", "mse", "rmse", "mae", "run_id"),
    key=("model", "fold", "h", "split"),
    text_columns=("model", "family", "split", "run_id"))

# spec MT2: Study B test metrics, keyed by model and interval.
STUDY_B_TEST = Table(
    name="Study B test metrics",
    columns=("model", "family", "interval_min", "n_rows", "mse", "rmse", "mae", "r2", "source",
             "run_id", "timestamp_utc"),
    key=("model", "interval_min"),
    text_columns=("model", "family", "source", "run_id", "timestamp_utc"))

# spec MT1b: Study B training and validation metrics (Table 6.3), same update rule.
STUDY_B_FIT = Table(
    name="Study B train/validation metrics",
    columns=("model", "family", "split", "n_rows", "mse", "rmse", "mae", "source", "run_id"),
    key=("model", "split"),
    text_columns=("model", "family", "split", "source", "run_id"))

LOCK_TIMEOUT_S = 60.0


def upsert_rows(path: str | os.PathLike, rows: pd.DataFrame, table: Table) -> pd.DataFrame:
    """spec MT2: put `rows` into the CSV at `path`, replacing only rows with the same key.

    Returns the whole table as written. Raises ValueError, and leaves the file untouched,
    if `rows` or the existing file does not have exactly the table's columns, or if `rows`
    has an empty or repeated key.
    """
    path = Path(path)
    new = _conform(rows, table, "the new rows")
    if new[list(table.key)].isna().any(axis=None):
        raise ValueError(f"The new rows have an empty key column {table.key}.")
    repeated = new[new.duplicated(list(table.key), keep=False)]
    if not repeated.empty:
        raise ValueError(f"The new rows repeat a key {table.key}:\n{repeated.to_string(index=False)}")

    with _file_lock(path):
        if path.exists():
            old = _conform(read_table(path, table), table, str(path))
            replaced = _key_strings(old, table.key).isin(set(_key_strings(new, table.key)))
            merged = pd.concat([old[~replaced], new], ignore_index=True)
        else:
            merged = new
        merged = merged.sort_values(list(table.key), key=_sortable, kind="mergesort",
                                    ignore_index=True)
        atomic_write_csv(merged, path)
    return merged


def read_table(path: str | os.PathLike, table: Table) -> pd.DataFrame:
    """Read a shared CSV with its text columns kept as text."""
    return pd.read_csv(path, dtype={c: str for c in table.text_columns})


def atomic_write_csv(frame: pd.DataFrame, path: str | os.PathLike,
                     compression: str | None = None) -> None:
    """spec MT2: write to a temporary file in the same folder, then rename it over `path`.

    Lines end in "\\n" on every machine. With compression="gzip" the gzip header carries no
    time stamp, so the same table always gives the same bytes (clean git diffs).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        if compression is None:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
                frame.to_csv(fh, index=False, lineterminator="\n")
                fh.flush()
                os.fsync(fh.fileno())
        elif compression == "gzip":
            # No file name and no time in the gzip header (pandas would store the random
            # temporary name), so the same table always gives the same bytes.
            with os.fdopen(fd, "wb") as raw, \
                    gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as packed, \
                    TextIOWrapper(packed, encoding="utf-8", newline="") as text:
                frame.to_csv(text, index=False, lineterminator="\n")
                text.flush()
                packed.flush()
                raw.flush()
                os.fsync(raw.fileno())
        else:
            raise ValueError(f"Unsupported compression {compression!r}.")
        os.replace(tmp_name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp_name)
        raise


def _conform(frame: pd.DataFrame, table: Table, what: str) -> pd.DataFrame:
    """Return `frame` in the table's column order, or raise if the columns differ."""
    missing = [c for c in table.columns if c not in frame.columns]
    extra = [c for c in frame.columns if c not in table.columns]
    if missing or extra:
        raise ValueError(f"{what} do not match the {table.name} columns {list(table.columns)}: "
                         f"missing {missing}, unexpected {extra}.")
    return frame.loc[:, list(table.columns)].reset_index(drop=True)


def _key_strings(frame: pd.DataFrame, key: tuple[str, ...]) -> pd.Series:
    """One string per row for matching keys, so 2 and 2.0 or 2 and "2" count as the same."""
    parts = [frame[c].map(_key_part) for c in key]
    return pd.Series(["\x1f".join(values) for values in zip(*parts)], index=frame.index)


def _key_part(value: object) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _sortable(column: pd.Series) -> pd.Series:
    """Sort a key column by number when every value is a number, otherwise as text."""
    numbers = pd.to_numeric(column, errors="coerce")
    return numbers if numbers.notna().all() else column.astype(str)


@contextlib.contextmanager
def _file_lock(path: Path, timeout_s: float = LOCK_TIMEOUT_S):
    """Hold `.<name>.lock` next to `path` while the CSV is read, merged and replaced."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(f".{path.name}.lock")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{lock} has existed for {timeout_s:.0f} s. Another process may be writing "
                    f"{path.name}; if none is, delete the lock file and run again.") from None
            time.sleep(0.2)
    try:
        try:
            os.write(fd, f"{os.getpid()}\n".encode())
        finally:
            os.close(fd)
        yield
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(lock)


# --- writers for the shared metric files (MT1, MT1b, MT3) -----------------------------------

METRIC_TABLES = {"test": STUDY_A_TEST, "fold": FOLD,
                 "sampling_test": STUDY_B_TEST, "sampling_fit": STUDY_B_FIT}


def write_test_metrics(cfg: Config, rows: pd.DataFrame) -> pd.DataFrame:
    """spec MT1, MT2: update results/test_metrics.csv with this notebook's rows."""
    return _write_metrics(cfg, "test", rows)


def write_fold_metrics(cfg: Config, rows: pd.DataFrame) -> pd.DataFrame:
    """spec MT3: update results/fold_metrics.csv with this notebook's rows."""
    return _write_metrics(cfg, "fold", rows)


def write_sampling_test_metrics(cfg: Config, rows: pd.DataFrame) -> pd.DataFrame:
    """spec MT1, MT2: update results/sampling_test_metrics.csv with this notebook's rows."""
    return _write_metrics(cfg, "sampling_test", rows)


def write_sampling_fit_metrics(cfg: Config, rows: pd.DataFrame) -> pd.DataFrame:
    """spec MT1b: update results/sampling_fit_metrics.csv with this notebook's rows."""
    return _write_metrics(cfg, "sampling_fit", rows)


def _write_metrics(cfg: Config, key: str, rows: pd.DataFrame) -> pd.DataFrame:
    from common.paths import metrics_file
    return upsert_rows(metrics_file(cfg, key), rows, METRIC_TABLES[key])


# --- forecasts (RP1) -------------------------------------------------------------------------

FORECAST_COLUMNS = ("study", "model", "seed", "split", "origin_time", "h", "lead_min",
                    "y_true", "y_pred")
STUDY_A = "A"
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"  # as in the data files


def forecast_frame(cfg: Config, model: str, split: str, origins: np.ndarray,
                   time_index: pd.DatetimeIndex, y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """spec RP1: the long format for one split, one row per (origin, h), in degrees C.

    `y_true` and `y_pred` have shape (n_origins, H); column h-1 is the step h forecast.
    """
    origins = np.asarray(origins)
    y_true = np.asarray(y_true, dtype="float64")
    y_pred = np.asarray(y_pred, dtype="float64")
    if y_pred.ndim != 2 or y_true.shape != y_pred.shape or y_pred.shape[0] != origins.size:
        raise ValueError(f"Expected y_true and y_pred of shape ({origins.size}, H); got "
                         f"{y_true.shape} and {y_pred.shape}.")
    n, horizon = y_pred.shape
    h = np.tile(np.arange(1, horizon + 1), n)
    return pd.DataFrame({
        "study": STUDY_A, "model": model, "seed": cfg.study_a.seed, "split": split,
        "origin_time": np.repeat(time_index[origins].strftime(TIME_FORMAT).to_numpy(), horizon),
        "h": h, "lead_min": h * cfg.study_a.step_min,
        "y_true": y_true.reshape(-1), "y_pred": y_pred.reshape(-1)})


def forecasts_path(cfg: Config, model: str) -> Path:
    """spec RP1: results/forecasts/studyA/<model>.csv.gz, the validation and test forecasts
    (split F1 .. F5 | test).

    The in-sample training forecasts of ME6 are not saved (user decision 2026-11-29): only
    their metrics are kept, as the split = train rows of fold_metrics.csv (MT3)."""
    from common.paths import forecasts_dir
    return forecasts_dir(cfg) / f"{model}.csv.gz"


def save_forecasts(cfg: Config, model: str, frame: pd.DataFrame) -> Path:
    """spec RP1: write every forecast of one model; replaces only that model's own file."""
    if set(frame.columns) != set(FORECAST_COLUMNS):
        raise ValueError(f"Forecast columns must be {list(FORECAST_COLUMNS)}; got {list(frame.columns)}.")
    frame = frame.loc[:, list(FORECAST_COLUMNS)]
    if set(frame["model"]) != {model}:
        raise ValueError(f"The forecast table holds models {sorted(set(frame['model']))}, not only {model!r}.")
    allowed = {f"F{k}" for k in range(1, cfg.study_a.n_folds + 1)} | {"test"}
    if not set(frame["split"]) <= allowed:
        raise ValueError(f"Unexpected splits {sorted(set(frame['split']) - allowed)}; RP1 allows "
                         "F1 .. F5 and test.")
    if frame[["y_true", "y_pred"]].isna().any(axis=None):
        raise ValueError("Forecast table has missing values.")
    if frame.duplicated(["split", "origin_time", "h"]).any():
        raise ValueError("Forecast table repeats a (split, origin_time, h) key.")
    path = forecasts_path(cfg, model)
    atomic_write_csv(frame, path, compression="gzip")
    return path


def read_forecasts(cfg: Config, model: str) -> pd.DataFrame:
    """Read a forecast file of RP1."""
    return pd.read_csv(forecasts_path(cfg, model),
                       dtype={"study": str, "model": str, "split": str, "origin_time": str})


def save_final_parameters(cfg: Config, run: Run, names: list[str], params: np.ndarray,
                          study: str = "a", fitted_on: str | None = None) -> Path:
    """spec MO1: the final model of a statistical type, i.e. its parameters estimated on all
    development rows (the fit used for the test set) -> models/studyA/<model>/parameters.json.
    spec v2 V2-SB5: study="b" writes models/studyB/<model>/parameters.json; `fitted_on` then
    names the rows the parameters were estimated on (the Study B training file)."""
    from common.paths import model_dir
    params = np.asarray(params, dtype="float64")
    if len(names) != params.size:
        raise ValueError(f"{len(names)} names for {params.size} parameters.")
    payload = {"model": run.model, "run_id": run.run_id,
               "fitted_on_rows": fitted_on or f"0-{cfg.study_a.development_rows - 1}",
               "config_sha256": run.cfg.sha256, "commit": run.git["commit"],
               "parameters": {name: float(value) for name, value in zip(names, params)}}
    path = model_dir(cfg, study, run.model) / "parameters.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


# --- run record and manifest (RP3, TR3, TR5, CF5, RP7) ---------------------------------------

def set_seeds(seed: int) -> None:
    """spec TR3: set the Python, NumPy, PyTorch and TensorFlow seeds; call before every fit.

    PyTorch and TensorFlow are seeded only if the notebook has imported them, so a PyTorch
    notebook never loads TensorFlow just to seed it.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    tensorflow = sys.modules.get("tensorflow")
    if tensorflow is not None:
        tensorflow.random.set_seed(seed)
    keras = sys.modules.get("keras")
    if keras is not None and hasattr(getattr(keras, "utils", None), "set_random_seed"):
        keras.utils.set_random_seed(seed)


@dataclass
class Run:
    """One notebook run: its id, provenance, timings and notes for the manifest (RP3)."""
    cfg: Config
    study: str
    model: str
    run_id: str
    timestamp_utc: str
    git: dict[str, Any]
    timings_s: dict[str, float] = field(default_factory=dict)
    notes: dict[str, Any] = field(default_factory=dict)
    data_files: list[DataFile] = field(default_factory=list)

    @property
    def fields(self) -> dict[str, str]:
        """The run columns of the metric CSVs (MT2, MT3)."""
        return {"run_id": self.run_id, "timestamp_utc": self.timestamp_utc,
                "config_sha256": self.cfg.sha256, "commit": self.git["commit"]}

    @contextlib.contextmanager
    def timer(self, stage: str):
        """spec TR5: time one stage (e.g. "fit F1", "forecast test")."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings_s[stage] = round(time.perf_counter() - start, 6)

    def note(self, **values: Any) -> None:
        """spec TR5, RP3: record e.g. param_count, inference_s_per_origin, arima_orders."""
        self.notes.update(values)

    def add_data_file(self, file: DataFile) -> None:
        """spec DL3, RP3: the data path, source and hash used by this run."""
        self.data_files.append(file)

    def write_manifest(self) -> Path:
        """spec RP3, CF5, TR5, RP7: results/manifests/<run_id>.json."""
        from common.paths import manifests_dir
        section = self.cfg.models if self.study == STUDY_A else self.cfg.study_b.models
        if self.study == STUDY_A:
            seed = self.cfg.study_a.seed
            settings = {"study_a": self.cfg.study_a.to_dict(), "training": self.cfg.training.to_dict(),
                        "model": section[self.model].to_dict()}
        else:  # Study B: the notebook's own as-run settings (SS0b); seed None = none set
            seed = section[self.model].settings.get("seed")
            settings = {"model": section[self.model].to_dict()}
        manifest = {
            "run_id": self.run_id,
            "study": self.study,
            "model": self.model,
            "model_name": section[self.model].name,
            "family": section[self.model].family,
            "notebook": section[self.model].notebook,
            "started_utc": self.timestamp_utc,
            "finished_utc": _utc_now(),
            "seed": seed,
            "settings": settings,
            "timings_s": self.timings_s,
            "notes": self.notes,
            "data_files": [{"relative_path": f.relative_path, "path": str(f.path), "source": f.source,
                            "sha256": f.sha256, "expected_sha256": f.expected_sha256}
                           for f in self.data_files],
            "git": self.git,
            "config": {"file": self.cfg.file_path.name, "sha256": self.cfg.sha256,
                       "text": self.cfg.text},
            "environment": environment_info(),
        }
        path = manifests_dir(self.cfg) / f"{self.run_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
        os.replace(tmp, path)
        return path


def start_run(cfg: Config, model: str, study: str = STUDY_A) -> Run:
    """spec RP3: start the record of one notebook run for `model` (a key of cfg.models, or of
    cfg.study_b.models for study "B"). The run_id is <UTC start>_<study>_<model>."""
    section = cfg.models if study == STUDY_A else cfg.study_b.models
    if model not in section:
        raise KeyError(f"{model!r} is not a model of study {study} in {cfg.file_path.name}.")
    now = datetime.now(timezone.utc)
    return Run(cfg=cfg, study=study, model=model,
               run_id=f"{now:%Y%m%dT%H%M%SZ}_{study}_{model}",
               timestamp_utc=now.strftime("%Y-%m-%dT%H:%M:%SZ"), git=git_info(cfg.repo_root))


_LIBRARIES = ("numpy", "pandas", "scipy", "statsmodels", "pmdarima", "scikit-learn", "torch",
              "tensorflow", "keras", "transformers", "chronos-forecasting", "matplotlib",
              "seaborn", "PyYAML")


def environment_info() -> dict[str, Any]:
    """spec TR5, RP7: Python, platform, hardware, library versions and the full `pip freeze`."""
    from common.paths import in_colab
    freeze = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
                     if d.metadata["Name"]}, key=str.lower)
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "in_colab": in_colab(),
        "hardware": {"machine": platform.machine(), "processor": platform.processor(),
                     "cpu_count": os.cpu_count(), "gpus": _gpu_names()},
        "libraries": {name: _version(name) for name in _LIBRARIES},
        "pip_freeze": freeze,
    }


def git_info(root: Path) -> dict[str, Any]:
    """spec TR5, RP3: the commit the code ran from, and whether the working tree had changes."""
    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True,
                              encoding="utf-8").stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": "unknown", "branch": "unknown", "dirty": None}


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _gpu_names() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, check=True, encoding="utf-8", timeout=20).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except (OSError, subprocess.SubprocessError):
        return []


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- copy to Google Drive (DL6, MO1) ---------------------------------------------------------

def export_to_drive(cfg: Config, files: Iterable[str | os.PathLike], run: Run,
                    only_in_colab: bool = True) -> list[Path]:
    """spec DL6, MO1: copy this run's outputs to <Drive>/<thesis_folder>/results/ (and models/).

    In Colab the clone is temporary, so every notebook ends with this copy; elsewhere the
    outputs stay in the repo and nothing is copied, unless only_in_colab=False.
    For a shared metric CSV, only this run's rows (same run_id) are merged into the Drive
    copy, by key (MT2): notebooks run in separate Colab sessions keep each other's rows, and
    a stale row in one clone cannot overwrite a newer row on Drive.
    """
    from common.paths import drive_root, in_colab, metrics_file, models_dir, results_dir
    if only_in_colab and not in_colab():
        print("Not in Colab: the outputs stay in the repo; no Drive copy (DL6).")
        return []
    root = drive_root(cfg, mount=True)
    if root is None:
        raise FileNotFoundError("Google Drive is not available, so the outputs cannot be copied (DL6).")
    drive = cfg.paths.drive
    thesis = root / drive.thesis_folder
    targets = {results_dir(cfg).resolve(): thesis / drive.results_folder,
               models_dir(cfg).resolve(): thesis / drive.models_folder}
    tables = {metrics_file(cfg, key).resolve(): table for key, table in METRIC_TABLES.items()}
    copied = []
    for file in files:
        file = Path(file).resolve()
        base = next((b for b in targets if b in file.parents), None)
        if base is None:
            raise ValueError(f"{file} is not under the results or models folder.")
        target = targets[base] / file.relative_to(base)
        target.parent.mkdir(parents=True, exist_ok=True)
        if file in tables:
            rows = read_table(file, tables[file])
            upsert_rows(target, rows[rows["run_id"] == run.run_id], tables[file])
        else:
            shutil.copy2(file, target)
        copied.append(target)
        print(f"Drive copy: {target}")
    return copied
