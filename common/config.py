"""Load and check config.yml, the single source of every parameter and path (spec CF1-CF5).

    from common.config import load_config
    cfg = load_config()                      # config.yml at the repo root
    cfg = load_config("config_trial.yml")    # an exploratory copy, passed by name (CF4)
    cfg.paths.results_dir                    # attribute access; cfg["paths"] also works

load_config() stops with one message that lists every missing, unknown (e.g. misspelled)
or wrongly typed key (CF3). The returned config is read-only, and it carries the file's
text and SHA-256 for the run manifest (CF5).
"""
from __future__ import annotations

import copy
import difflib
import hashlib
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from common.paths import CONFIG_FILE, find_repo_root


class ConfigError(ValueError):
    """config.yml is missing, malformed, or has missing, unknown or wrongly typed keys (CF3)."""


# --- schema --------------------------------------------------------------------------------
# A dict is a section whose keys are all required; ANY_KEY stands for user-chosen key names
# (e.g. model names), each checked against the same sub-schema. A type (or tuple of types)
# is a leaf. ListOf(t) is a list whose items are of type t.

ANY_KEY = "*"


class ListOf:
    def __init__(self, item_type: type | tuple[type, ...]):
        self.item_type = item_type


NUMBER = (int, float)
NONE = type(None)

# Every model section starts with these keys (MD1).
_MODEL = {"name": str, "family": str, "notebook": str}
# Learning-rate schedules as run (MD7, TR2) and the keys each one needs.
LR_SCHEDULES = {
    "constant": (),
    "step_lr": ("lr_step_epochs", "lr_gamma"),            # Transformer: StepLR once per epoch
    "onecycle": ("pct_start",),                           # PatchTST, TimeMixer: per batch
    "halving": ("lr_decay_factor", "lr_decay_divisor"),   # N-BEATS, AUNet: x factor every epochs // divisor
}

_STATSMODELS = {**_MODEL, "estimator": str, "order": ListOf(int), "trend": str,
                "seasonal_order": ListOf(int), "enforce_stationarity": bool,
                "enforce_invertibility": bool}
_RNN = {**_MODEL, "units": ListOf(int), "learning_rate": NUMBER, "lr_schedule": str,
        "batch_size": int}
_NBEATS = {**_MODEL, "basis": str, "n_blocks": int, "n_layers": int, "layer_size": int,
           "dropout": NUMBER, "learning_rate": NUMBER, "lr_schedule": str,
           "lr_decay_factor": NUMBER, "lr_decay_divisor": int, "grad_clip_norm": NUMBER,
           "batch_size": int}

SCHEMA: dict[str, Any] = {
    "families": ListOf(str),                                           # MD1
    "paths": {
        "data_dir": str,                                               # DL1, DL2
        "data_files": {                                                # DA1, DA2
            "study_a": str,
            "study_b": {"train": str, "val": str, "test": {ANY_KEY: str}},
        },
        "data_sha256": {ANY_KEY: str},                                 # DL3
        "eda_files": {ANY_KEY: str},                                   # DL5, CF6: EDA inputs (no fixed hash, DL3)
        "eda_outputs": {ANY_KEY: str},                                 # CF6: files the EDA notebooks write
        "drive": {                                                     # DL2, DL6, MO1
            "colab_mount_point": str,
            "colab_root": str,
            "root_env_var": str,
            "thesis_folder": str,
            "results_folder": str,
            "models_folder": str,
        },
        "results_dir": str,                                            # RP1, DL6
        "forecasts_dir": str,                                          # RP1
        "figures_dir": str,                                            # FG1
        "tables_dir": str,                                             # PL1, PL2, RP6
        "manifests_dir": str,                                          # RP3
        "models_dir": str,                                             # MO1
        "model_subdirs": {"study_a": str, "study_b": str},             # MO1
        "metrics_files": {                                             # MT1, MT1b, MT3
            "test": str, "fold": str, "sampling_test": str, "sampling_fit": str,
        },
        "archive": {"local_dir": str, "drive_dir": str},               # CL2
    },
    "data": {"time_column": str, "study_a_target": str, "study_b_target": str},   # DA1, DA2
    "study_a": {                                                       # SP1-SP3, FT10, ME6, TR3
        "n_rows": int, "step_min": int, "development_rows": int, "block_rows": int,
        "n_folds": int, "lookback": int, "horizon": int, "train_metric_start_row": int,
        "seed": int,
    },
    "training": {"loss": str, "optimizer": str, "epochs": int, "shuffle": bool,   # MD7, TR1
                 "scaling": str},
    "models": {                                                        # MD1, MD3, MD5, MD7, FT9
        "persistence": dict(_MODEL),
        "ma": {**_MODEL, "window": int},
        "ar": {**_MODEL, "lags": int, "trend": str},
        "arima": dict(_STATSMODELS),
        "sarima": dict(_STATSMODELS),
        "lstm": dict(_RNN),
        "gru": dict(_RNN),
        "hybrid": {**_MODEL, "lstm_units": int, "dense_units": ListOf(int),
                   "dense_activation": str, "learning_rate": NUMBER, "lr_schedule": str,
                   "batch_size": int,
                   "residual_arima": {"start_p": int, "start_q": int, "max_p": int, "max_q": int,
                                      "d": (int, NONE), "seasonal": bool, "stepwise": bool,
                                      "fallback_order": ListOf(int)}},
        "transformer": {**_MODEL, "d_model": int, "n_heads": int, "n_layers": int, "d_ff": int,
                        "dropout": NUMBER, "causal_mask": bool, "learning_rate": NUMBER,
                        "lr_schedule": str, "lr_step_epochs": int, "lr_gamma": NUMBER,
                        "grad_clip_norm": NUMBER, "batch_size": int},
        "nbeats": dict(_NBEATS),
        "dlinear": {**_MODEL, "moving_avg_kernel": int, "learning_rate": NUMBER,
                    "lr_schedule": str, "batch_size": int},
        "patchtst": {**_MODEL, "patch_len": int, "stride": int, "padding_patch": str,
                     "n_layers": int, "d_model": int, "n_heads": int, "d_ff": int,
                     "dropout": NUMBER, "attn_dropout": NUMBER, "head_dropout": NUMBER,
                     "norm": str, "activation": str, "res_attention": bool, "pre_norm": bool,
                     "pe": str, "learn_pe": bool, "revin": bool, "revin_affine": bool,
                     "subtract_last": bool, "decomposition": bool, "kernel_size": int,
                     "individual": bool, "fc_dropout": NUMBER,
                     "learning_rate": NUMBER, "lr_schedule": str, "pct_start": NUMBER,
                     "batch_size": int},
        "timemixer": {**_MODEL, "n_layers": int, "down_sampling_layers": int,
                      "down_sampling_window": int, "down_sampling_method": str,
                      "decomp_method": str, "moving_avg": int, "top_k": int, "label_len": int,
                      "use_future_temporal_feature": bool, "d_model": int, "d_ff": int,
                      "dropout": NUMBER, "channel_independence": bool, "use_norm": bool,
                      "embed": str, "freq": str, "learning_rate": NUMBER, "lr_schedule": str,
                      "pct_start": NUMBER, "batch_size": int},
        "aunet": {**_NBEATS, "n_heads": int, "attn_d_model": int, "attn_dropout": NUMBER,
                  "pe": str, "weight_decay": NUMBER},
        "timesfm": {**_MODEL, "model_id": str, "context": int, "point_forecast": str,
                    "frequency_id": int, "attn_implementation": str,
                    "inference_batch_size": int},
        "chronos": {**_MODEL, "model_id": str, "context": int, "point_forecast": str,
                    "quantile_levels": ListOf(NUMBER), "torch_dtype": str,
                    "inference_batch_size": int},
    },
    "scoring": {                                                       # ME3, ME5, ME7, ST1, ST3
        "report_h": ListOf(int),
        "choice_h": int,
        "reference_model": str,
        "dm": {"loss": str, "alternative": str, "hac_lag": str, "hln_correction": bool,
               "compare_with": ListOf(str), "best_vs_others": bool},
        "holm_alpha": float,
        "fold_tests": {"h": ListOf(int), "tests": ListOf(str)},
        "test_models": ListOf(str),
    },
    "study_b": {                                                       # SS0, SS0b, SS1
        "models": {
            ANY_KEY: {"name": str, "family": str, "notebook": str,
                      "asrun_commit": (str, NONE),                     # CL3, G5; null: new notebook
                      "rerun": bool,                                   # SS0c, SS5
                      "settings": dict},                               # SS0b: as-run values, keys as named in the notebook
        },
    },
}

# SS0b: every trained Study B model records at least these as-run settings.
STUDY_B_TRAINED_SETTINGS = ("lookback", "epochs", "batch_size", "learning_rate",
                            "restore_best_weights", "seed")

# The only values the code implements for these settings (the spec's choices). Anything
# else is a typo or a method change, and a method change is a spec change (G3).
ALLOWED = {
    "training.loss": {"mse"},                                          # FT6
    "training.optimizer": {"adam"},                                    # MD7
    "training.scaling": {"minmax"},                                    # PP1, PP2
    "scoring.dm.loss": {"squared_error"},                              # ST1
    "scoring.dm.alternative": {"two-sided", "less", "greater"},        # ST1 uses two-sided
    "scoring.dm.hac_lag": {"h-1"},                                     # ST1
    "point_forecast": {"mean", "median"},                              # FT9
    "estimator": {"ARIMA", "SARIMAX"},                                 # MD3, as run
    "trend": {"n", "c"},                                               # MD3, as run
}

# Keys that would hide a method or property of the config object under attribute access.
RESERVED_KEYS = frozenset({"get", "items", "keys", "values", "to_dict",
                           "repo_root", "file_path", "sha256", "text"})


# --- read-only config object ----------------------------------------------------------------

class Section(Mapping):
    """Read-only view of one config section, with attribute access (cfg.paths.results_dir)."""

    __slots__ = ("_data", "_where")

    def __init__(self, data: dict, where: str):
        object.__setattr__(self, "_data", data)
        object.__setattr__(self, "_where", where)

    def __getitem__(self, key: Any) -> Any:
        try:
            value = self._data[key]
        except KeyError:
            raise KeyError(f"{self._where}.{key} is not in the config"
                           f"{_did_you_mean(key, self._data)}") from None
        return _view(value, f"{self._where}.{key}")

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as err:
            raise AttributeError(err.args[0]) from None

    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("The config is read-only. Change config.yml instead (spec CF1, CF4).")

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return f"<config section {self._where}: {', '.join(map(str, self._data))}>"

    def to_dict(self) -> dict:
        """A deep, writable copy of this section."""
        return copy.deepcopy(self._data)


class Config(Section):
    """The whole config, plus where it came from (CF5)."""

    __slots__ = ("_repo_root", "_file_path", "_sha256", "_text")

    def __init__(self, data: dict, repo_root: Path, file_path: Path, sha256: str, text: str):
        super().__init__(data, "cfg")
        for slot, value in (("_repo_root", repo_root), ("_file_path", file_path),
                            ("_sha256", sha256), ("_text", text)):
            object.__setattr__(self, slot, value)

    @property
    def repo_root(self) -> Path:
        """The repo root that relative paths in the config refer to."""
        return self._repo_root

    @property
    def file_path(self) -> Path:
        """The config file that was loaded."""
        return self._file_path

    @property
    def sha256(self) -> str:
        """SHA-256 of the config file's bytes (CF5)."""
        return self._sha256

    @property
    def text(self) -> str:
        """The config file's text, saved with each run (CF5)."""
        return self._text


def _view(value: Any, where: str) -> Any:
    if isinstance(value, dict):
        return Section(value, where)
    if isinstance(value, list):
        return tuple(_view(item, f"{where}[{i}]") for i, item in enumerate(value))
    return value


# --- loading ---------------------------------------------------------------------------------

def load_config(name: str | os.PathLike = CONFIG_FILE,
                root: str | os.PathLike | None = None) -> Config:
    """Load, check and return the config (spec CF3).

    `name` is a file name at the repo root (e.g. "config_trial.yml", CF4) or a path.
    `root` is the repo root; by default it is found by walking up from the working
    directory (DL2, DL4).
    """
    repo_root = Path(root).resolve() if root is not None else find_repo_root()
    path = Path(name)
    if not path.is_absolute():
        path = repo_root / path
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)  # a SafeLoader subclass: no code runs
    except yaml.YAMLError as err:
        raise ConfigError(f"{path.name} is not valid YAML:\n{err}") from None
    except ConfigError as err:
        raise ConfigError(f"{path.name}: {err}") from None

    errors: list[str] = []
    _check_schema(data, SCHEMA, "cfg", errors)
    if not errors:
        _check_values(data, repo_root, errors)
        errors += _check_separate_outputs(path, data, repo_root)
    if errors:
        raise ConfigError(f"{path.name} has {len(errors)} problem(s) (spec CF3):\n  - "
                          + "\n  - ".join(errors))
    return Config(data, repo_root=repo_root, file_path=path,
                  sha256=hashlib.sha256(raw).hexdigest(), text=text)


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects a repeated key instead of silently keeping the last one."""


def _construct_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict:
    loader.flatten_mapping(node)
    mapping: dict = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ConfigError(f"Key {key!r} appears twice (line {key_node.start_mark.line + 1}).")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping)


# --- checks ----------------------------------------------------------------------------------

def _check_schema(node: Any, schema: Any, where: str, errors: list[str]) -> None:
    """Collect every missing, unknown or wrongly typed key (spec CF3)."""
    if isinstance(schema, dict):
        if not isinstance(node, dict):
            errors.append(f"{where}: must be a section, found {_type_name(node)}")
            return
        for key in node:
            if key in RESERVED_KEYS:
                errors.append(f"{where}.{key}: '{key}' is a reserved name; rename the key")
        if ANY_KEY in schema:
            if not node:
                errors.append(f"{where}: must not be empty")
            for key, value in node.items():
                _check_schema(value, schema[ANY_KEY], f"{where}.{key}", errors)
            return
        for key, sub_schema in schema.items():
            if key not in node:
                found = _closest(key, [k for k in node if k not in schema])
                hint = f" (found {found!r} instead: misspelled?)" if found else ""
                errors.append(f"{where}.{key}: missing{hint}")
            else:
                _check_schema(node[key], sub_schema, f"{where}.{key}", errors)
        for key in node:
            if key not in schema:
                errors.append(f"{where}.{key}: unknown key{_did_you_mean(key, schema)}")
    elif isinstance(schema, ListOf):
        if not isinstance(node, list):
            errors.append(f"{where}: must be a list, found {_type_name(node)}")
            return
        for i, item in enumerate(node):
            if not _is_instance(item, schema.item_type):
                errors.append(f"{where}[{i}]: must be {_type_name_of(schema.item_type)}, "
                              f"found {_type_name(item)}")
    elif not _is_instance(node, schema):
        errors.append(f"{where}: must be {_type_name_of(schema)}, found {_type_name(node)}")


def _check_values(data: dict, repo_root: Path, errors: list[str]) -> None:
    """Checks across keys that the schema alone cannot express."""
    paths = data["paths"]
    families = set(data["families"])

    # DA2, SP5: the Study B test files are keyed by their sampling interval in minutes.
    for interval in paths["data_files"]["study_b"]["test"]:
        if not (isinstance(interval, int) and not isinstance(interval, bool) and interval > 0):
            errors.append(f"cfg.paths.data_files.study_b.test.{interval}: the key must be "
                          "the sampling interval in minutes (a positive integer)")

    # DL3: every data file has an expected hash, and every hash belongs to a data file.
    files = paths["data_files"]
    listed = {files["study_a"], files["study_b"]["train"], files["study_b"]["val"],
              *files["study_b"]["test"].values()}
    hashed = set(paths["data_sha256"])
    for missing in sorted(listed - hashed):
        errors.append(f"cfg.paths.data_sha256: no expected SHA-256 for {missing!r} (DL3)")
    for extra in sorted(hashed - listed):
        errors.append(f"cfg.paths.data_sha256.{extra}: not a file listed in cfg.paths.data_files")
    for name, digest in paths["data_sha256"].items():
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            errors.append(f"cfg.paths.data_sha256.{name}: not a lower-case SHA-256 hex digest")

    # CL2: the archive must lie outside the repo.
    archive = (repo_root / paths["archive"]["local_dir"]).resolve()
    if archive == repo_root or repo_root in archive.parents:
        errors.append("cfg.paths.archive.local_dir: must be outside the repo (CL2)")

    # MD1 and SS0: each Study B model has a known family and an existing notebook.
    for key, model in data["study_b"]["models"].items():
        where = f"cfg.study_b.models.{key}"
        if model["family"] not in families:
            errors.append(f"{where}.family: {model['family']!r} is not one of {sorted(families)}")
        if not (repo_root / model["notebook"]).is_file():
            errors.append(f"{where}.notebook: {model['notebook']!r} does not exist")
        commit = model["asrun_commit"]
        if commit is None:
            if not model["rerun"]:
                errors.append(f"{where}.asrun_commit: needed when rerun is false (its as-run "
                              "rows come from that commit, CL3)")
        elif not (7 <= len(commit) <= 40 and all(c in "0123456789abcdef" for c in commit)):
            errors.append(f"{where}.asrun_commit: {commit!r} is not a git commit hash")
        if model["family"] == "deep_learning":
            for name in STUDY_B_TRAINED_SETTINGS:
                if name not in model["settings"]:
                    errors.append(f"{where}.settings.{name}: missing (SS0b: as-run value; "
                                  "null for a seed that was not set)")

    _check_study_a(data, errors)
    _check_models(data, families, errors)
    _check_scoring(data, errors)
    _check_allowed(data, errors)


def _check_study_a(data: dict, errors: list[str]) -> None:
    """SP1-SP3, FT3-FT5, ME6: the split sizes must fit together."""
    a = data["study_a"]
    where = "cfg.study_a"
    if a["development_rows"] != a["block_rows"] * (a["n_folds"] + 1):
        errors.append(f"{where}: development_rows must equal block_rows x (n_folds + 1) (SP1-SP3)")
    if not a["development_rows"] + a["horizon"] < a["n_rows"]:
        errors.append(f"{where}: the test set must hold more than horizon rows (SP1, FT3)")
    if not (a["lookback"] > 0 and a["horizon"] > 0):
        errors.append(f"{where}: lookback and horizon must be positive (FT10)")
    if not a["lookback"] + a["horizon"] <= a["block_rows"]:
        errors.append(f"{where}: fold 1 needs at least one training sample (FT5)")
    if not a["lookback"] <= a["train_metric_start_row"] < a["block_rows"] - a["horizon"]:
        errors.append(f"{where}.train_metric_start_row: must be at least lookback (every model "
                      "can then forecast from the first training-metric origin) and leave "
                      "fold 1 some origins (ME6)")
    if a["step_min"] <= 0:
        errors.append(f"{where}.step_min: must be positive")


def _check_models(data: dict, families: set, errors: list[str]) -> None:
    """MD1, MD7, TR2, FT9: families, learning-rate schedules and foundation context."""
    epochs = data["training"]["epochs"]
    if epochs <= 0:
        errors.append("cfg.training.epochs: must be positive (TR1)")
    for key, model in data["models"].items():
        where = f"cfg.models.{key}"
        if model["family"] not in families:
            errors.append(f"{where}.family: {model['family']!r} is not one of {sorted(families)}")
        schedule = model.get("lr_schedule")
        if schedule is not None:
            if schedule not in LR_SCHEDULES:
                errors.append(f"{where}.lr_schedule: {schedule!r} is not one of {sorted(LR_SCHEDULES)}")
            else:
                needed = set(LR_SCHEDULES[schedule])
                used = {k for k in model if k in {n for ks in LR_SCHEDULES.values() for n in ks}}
                for missing in sorted(needed - used):
                    errors.append(f"{where}.{missing}: needed by lr_schedule {schedule!r}")
                for unused in sorted(used - needed):
                    errors.append(f"{where}.{unused}: not used by lr_schedule {schedule!r}")
        if model["family"] == "foundation" and model["context"] != data["study_a"]["lookback"]:
            errors.append(f"{where}.context: must equal study_a.lookback (R0.6, FT9, D12)")


def _check_scoring(data: dict, errors: list[str]) -> None:
    """ME3, ME5, ME7, ST1, ST3: horizons and model names must exist."""
    s = data["scoring"]
    models = set(data["models"])
    horizon = data["study_a"]["horizon"]
    for name, values in (("report_h", s["report_h"]), ("fold_tests.h", s["fold_tests"]["h"]),
                         ("choice_h", [s["choice_h"]])):
        for h in values:
            if not 1 <= h <= horizon:
                errors.append(f"cfg.scoring.{name}: h = {h} is outside 1..{horizon}")
    for name, values in (("reference_model", [s["reference_model"]]),
                         ("dm.compare_with", s["dm"]["compare_with"]),
                         ("test_models", s["test_models"])):
        for model in values:
            if model not in models:
                errors.append(f"cfg.scoring.{name}: {model!r} is not a model in cfg.models"
                              f"{_did_you_mean(model, models)}")
    if len(set(s["test_models"])) != len(s["test_models"]):
        errors.append("cfg.scoring.test_models: a model is listed twice")
    if not 0 < s["holm_alpha"] < 1:
        errors.append("cfg.scoring.holm_alpha: must be between 0 and 1")


def _check_allowed(data: dict, errors: list[str]) -> None:
    """Settings that have only the values the code implements (see ALLOWED)."""
    def check(where: str, value: Any, allowed: set) -> None:
        if value not in allowed:
            errors.append(f"{where}: {value!r} is not one of {sorted(allowed)}")

    for dotted in ("training.loss", "training.optimizer", "training.scaling",
                   "scoring.dm.loss", "scoring.dm.alternative", "scoring.dm.hac_lag"):
        value: Any = data
        for part in dotted.split("."):
            value = value[part]
        check(f"cfg.{dotted}", value, ALLOWED[dotted])
    for key, model in data["models"].items():
        for field in ("point_forecast", "estimator", "trend"):
            if field in model:
                check(f"cfg.models.{key}.{field}", model[field], ALLOWED[field])


def _check_separate_outputs(path: Path, data: dict, repo_root: Path) -> list[str]:
    """CF4: a config other than config.yml must write to its own results and models folders,
    locally and on Drive, so trial results can never mix with thesis results."""
    main = repo_root / CONFIG_FILE
    if path.resolve() == main.resolve() or not main.is_file():
        return []
    main_paths = yaml.safe_load(main.read_text(encoding="utf-8")).get("paths", {})
    errors = []
    for key in ("results_dir", "models_dir"):
        mine = (repo_root / data["paths"][key]).resolve()
        thesis = (repo_root / main_paths.get(key, "")).resolve()
        if mine == thesis or thesis in mine.parents:
            errors.append(f"cfg.paths.{key}: {path.name} must not write into the thesis "
                          f"folder {main_paths.get(key)!r} of {CONFIG_FILE} (CF4)")
    main_drive = main_paths.get("drive", {})
    for key in ("results_folder", "models_folder"):
        mine = Path(data["paths"]["drive"]["thesis_folder"], data["paths"]["drive"][key])
        thesis = Path(main_drive.get("thesis_folder", ""), main_drive.get(key, ""))
        if mine == thesis or thesis in mine.parents:
            errors.append(f"cfg.paths.drive.{key}: {path.name} must not copy into the thesis "
                          f"Drive folder {thesis.as_posix()!r} of {CONFIG_FILE} (CF4)")
    return errors


def _is_instance(value: Any, expected: type | tuple[type, ...]) -> bool:
    expected_types = expected if isinstance(expected, tuple) else (expected,)
    if isinstance(value, bool):  # YAML true/false must not pass as an int or a float
        return bool in expected_types
    if isinstance(value, int) and float in expected_types:
        return True
    return isinstance(value, expected_types)


def _type_name(value: Any) -> str:
    return "nothing (null)" if value is None else type(value).__name__


def _type_name_of(expected: type | tuple[type, ...]) -> str:
    expected_types = expected if isinstance(expected, tuple) else (expected,)
    return " or ".join("null" if t is type(None) else t.__name__ for t in expected_types)


def _closest(key: Any, candidates: Any) -> str | None:
    names = [str(c) for c in candidates if c != ANY_KEY]
    close = difflib.get_close_matches(str(key), names, n=1)
    return close[0] if close else None


def _did_you_mean(key: Any, candidates: Any) -> str:
    close = _closest(key, candidates)
    return f" (did you mean {close!r}?)" if close else ""
