"""Tests for common/config.py and common/paths.py (spec CF1-CF5, DL2, DL4)."""
from __future__ import annotations

import hashlib

import pytest

from common.config import ConfigError, load_config
from common.paths import find_repo_root
from conftest import REPO_ROOT


def _write_variant(tmp_path, old: str, new: str):
    """A copy of the real config with one text replacement, in a fake root (CF4-style copy)."""
    (tmp_path / "data").mkdir(exist_ok=True)
    text = (REPO_ROOT / "config.yml").read_text(encoding="utf-8")
    assert old in text, f"test setup: {old!r} not in config.yml"
    (tmp_path / "config.yml").write_text(text.replace(old, new, 1), encoding="utf-8")
    return tmp_path


def _load_variant(tmp_path, old: str, new: str):
    root = _write_variant(tmp_path, old, new)
    # the notebook paths are checked relative to the root, so use the real repo as root
    # and load the variant file by absolute path
    return load_config(root / "config.yml", root=REPO_ROOT)


def test_real_config_loads(real_cfg):
    assert real_cfg.paths.results_dir == "results"
    assert real_cfg["paths"]["models_dir"] == "models"
    assert real_cfg.paths.data_files.study_b.test[10] == "sampling/10min_test.csv"
    assert real_cfg.repo_root == REPO_ROOT
    raw = (REPO_ROOT / "config.yml").read_bytes()
    assert real_cfg.sha256 == hashlib.sha256(raw).hexdigest()  # CF5
    assert real_cfg.text == raw.decode("utf-8")


def test_config_values_match_spec(real_cfg):
    """CF4: thesis values equal the spec (DL3 hashes, CL2 archive, MD1 families)."""
    assert real_cfg.paths.data_sha256["final_df_002.csv"] == (
        "5a1cd0d6601eb7306db7c4dbe6ffe769a0008c2b5203f952b7be342a5cc0eacb")
    assert real_cfg.paths.archive.local_dir == "../archive/2026-11-29_before_rerun"
    assert real_cfg.paths.drive.thesis_folder == "MSC Research Thesis"
    assert set(real_cfg.families) == {"baseline", "statistical", "deep_learning", "foundation"}
    trained = {k: m for k, m in real_cfg.study_b.models.items() if m.family == "deep_learning"}
    assert [k for k, m in trained.items() if m.rerun] == ["transformer"]  # SS5
    assert len(trained) == 9  # SS0: the nine sampling notebooks
    assert real_cfg.study_b.models.persistence.asrun_commit is None  # SS1: new notebook
    assert trained["transformer"].settings.seed == 2021 and trained["lstm"].settings.seed is None  # SS0b, SS5


def test_study_a_and_model_values_match_spec(real_cfg):
    """CF4: the thesis values equal the spec (SP1-SP3, FT10, ME6, TR1, TR3, MD3, MD7, FT9)."""
    a = real_cfg.study_a
    assert (a.n_rows, a.development_rows, a.block_rows, a.n_folds) == (5760, 4608, 768, 5)
    assert (a.lookback, a.horizon, a.step_min, a.train_metric_start_row, a.seed) == (72, 6, 10, 240, 2021)
    assert (real_cfg.training.epochs, real_cfg.training.shuffle) == (200, False)
    m = real_cfg.models
    assert len(m) == 16 and list(real_cfg.scoring.test_models) == list(m)
    assert (m.ma.window, m.ar.lags, tuple(m.arima.order), m.arima.trend) == (4, 5, (1, 0, 5), "c")
    assert tuple(m.sarima.seasonal_order) == (1, 1, 1, 6)   # spec v2 V2-R1: s = 6 as run (v1 MD3/MD6 said 120)
    assert (m.sarima.enforce_stationarity, m.sarima.enforce_invertibility) == (False, False)
    assert tuple(m.lstm.units) == tuple(m.gru.units) == (75, 30, 30)
    assert {k: m[k].batch_size for k in ("lstm", "gru", "hybrid", "transformer", "nbeats", "dlinear",
                                          "patchtst", "timemixer", "aunet")} == {
        "lstm": 64, "gru": 64, "hybrid": 64, "transformer": 64, "nbeats": 64, "dlinear": 32,
        "patchtst": 64, "timemixer": 64, "aunet": 64}
    assert {k: m[k].learning_rate for k in ("lstm", "gru", "hybrid", "transformer", "nbeats",
                                             "dlinear", "patchtst", "timemixer", "aunet")} == {
        "lstm": 1e-3, "gru": 1e-3, "hybrid": 1e-3, "transformer": 5e-4, "nbeats": 1e-4,
        "dlinear": 4e-4, "patchtst": 1e-4, "timemixer": 1e-2, "aunet": 1e-4}
    assert (m.transformer.d_model, m.transformer.n_heads, m.transformer.n_layers,
            m.transformer.d_ff, m.transformer.lr_gamma, m.transformer.grad_clip_norm) == (
        250, 10, 2, 2048, 0.95, 0.7)
    assert (m.hybrid.residual_arima.max_p, m.hybrid.residual_arima.max_q,
            m.hybrid.residual_arima.d, m.hybrid.residual_arima.seasonal) == (3, 3, None, False)
    assert (m.timesfm.model_id, m.timesfm.point_forecast, m.timesfm.frequency_id) == (
        "google/timesfm-2.0-500m-pytorch", "mean", 0)
    assert (m.chronos.model_id, m.chronos.point_forecast) == ("amazon/chronos-bolt-small", "median")
    assert m.timesfm.context == m.chronos.context == 72
    s = real_cfg.scoring
    assert (tuple(s.report_h), s.choice_h, s.holm_alpha, s.reference_model) == ((1, 6), 6, 0.05, "persistence")


def test_lr_schedule_keys_must_match(tmp_path):
    with pytest.raises(ConfigError, match=r"nbeats\.lr_decay_factor: not used by lr_schedule 'constant'"):
        _load_variant(tmp_path, "    lr_schedule: halving                   # as run (TR2): lr x 0.5",
                      "    lr_schedule: constant                  # as run (TR2): lr x 0.5")


def test_foundation_context_must_equal_lookback(tmp_path):
    with pytest.raises(ConfigError, match=r"chronos\.context: must equal study_a\.lookback"):
        _load_variant(tmp_path, "    context: 72                            # FT9, D12\n",
                      "    context: 96                            # FT9, D12\n")


def test_unknown_model_in_scoring_is_reported(tmp_path):
    with pytest.raises(ConfigError, match=r"scoring\.reference_model: 'persistance' is not a model"):
        _load_variant(tmp_path, "reference_model: persistence", "reference_model: persistance")


def test_unsupported_method_value_is_reported(tmp_path):
    with pytest.raises(ConfigError, match=r"training\.scaling: 'zscore' is not one of \['minmax'\]"):
        _load_variant(tmp_path, "scaling: minmax", "scaling: zscore")


def test_trial_config_must_use_its_own_folders(tmp_path):
    """CF4: an exploratory copy may not write into the thesis results, locally or on Drive."""
    text = (REPO_ROOT / "config.yml").read_text(encoding="utf-8")
    trial = tmp_path / "config_trial.yml"
    trial.write_text(text, encoding="utf-8")  # an unchanged copy points at the thesis folders
    with pytest.raises(ConfigError) as err:
        load_config(trial, root=REPO_ROOT)
    for key in ("results_dir", "models_dir", "drive.results_folder", "drive.models_folder"):
        assert f"cfg.paths.{key}" in str(err.value)
    separate = (text.replace("results_dir: results ", "results_dir: results_trial ")
                .replace("models_dir: models ", "models_dir: results_trial/models ")
                .replace("results_folder: results ", "results_folder: results_trial ")
                .replace("models_folder: models ", "models_folder: results_trial/models "))
    trial.write_text(separate, encoding="utf-8")
    assert load_config(trial, root=REPO_ROOT).paths.results_dir == "results_trial"


def test_config_is_read_only(real_cfg):
    with pytest.raises(TypeError):
        real_cfg.paths.results_dir = "elsewhere"
    lists = real_cfg.families
    assert isinstance(lists, tuple)  # lists come back as tuples, so they cannot be changed


def test_unknown_attribute_names_the_key(real_cfg):
    with pytest.raises(AttributeError, match=r"cfg\.paths\.result_dir.*did you mean 'results_dir'"):
        real_cfg.paths.result_dir


def test_missing_key_is_reported(tmp_path):
    with pytest.raises(ConfigError, match=r"cfg\.paths\.models_dir: missing"):
        _load_variant(tmp_path, "  models_dir: models", "")


def test_misspelled_key_is_reported(tmp_path):
    with pytest.raises(ConfigError) as err:
        _load_variant(tmp_path, "  results_dir: results", "  result_dir: results")
    message = str(err.value)
    assert "cfg.paths.results_dir: missing (found 'result_dir' instead: misspelled?)" in message
    assert "cfg.paths.result_dir: unknown key (did you mean 'results_dir'?)" in message


def test_wrong_type_is_reported(tmp_path):
    with pytest.raises(ConfigError, match=r"cfg\.study_b\.models\.lstm\.rerun: must be bool"):
        _load_variant(tmp_path, "rerun: false", "rerun: 0")


def test_duplicate_key_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="appears twice"):
        _load_variant(tmp_path, "  models_dir: models", "  models_dir: models\n  models_dir: other")


def test_unknown_family_is_reported(tmp_path):
    with pytest.raises(ConfigError, match=r"lstm\.family: 'deep' is not one of"):
        _load_variant(tmp_path, "family: deep_learning", "family: deep")


def test_missing_hash_is_reported(tmp_path):
    with pytest.raises(ConfigError, match=r"no expected SHA-256 for 'sampling/8min_test.csv'"):
        _load_variant(tmp_path, "    sampling/8min_test.csv: 79af", "    sampling/8min_test_old.csv: 79af")


def test_archive_inside_repo_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="archive.local_dir: must be outside the repo"):
        _load_variant(tmp_path, "local_dir: ../archive/", "local_dir: archive/")


def test_find_repo_root_from_a_notebook_folder():
    assert find_repo_root(REPO_ROOT / "lstm-gru-models" / "notebooks") == REPO_ROOT
    assert find_repo_root(REPO_ROOT / "data" / "sampling") == REPO_ROOT


def test_find_repo_root_needs_config(tmp_path):
    (tmp_path / "data").mkdir()  # a data/ folder without config.yml is not the root
    with pytest.raises(FileNotFoundError, match="Repo root not found"):
        find_repo_root(tmp_path)
