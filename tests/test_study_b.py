"""Tests for common/study_b.py (spec DA2, DA4, SS1, AC6, MT1, MT1b, MT2)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from common import acceptance, io, study_b
from common.paths import metrics_file


@pytest.fixture
def out_cfg(tmp_path, monkeypatch, real_cfg):
    import common.paths as paths
    monkeypatch.setattr(paths, "results_dir", lambda cfg: tmp_path / "results")
    monkeypatch.setattr(paths, "models_dir", lambda cfg: tmp_path / "models")
    return real_cfg


def test_splits_have_the_sp5_sizes(real_cfg):
    data = study_b.load_splits(real_cfg)
    assert (len(data.train), len(data.val)) == (5032, 838)
    assert {k: len(s) for k, s in data.test.items()} == {2: 2517, 4: 1259, 6: 839, 8: 630, 10: 504}


def test_error_metrics_match_sklearn():
    from sklearn.metrics import r2_score
    rng = np.random.default_rng(1)
    t = rng.normal(200, 3, 50)
    p = t + rng.normal(0, 1, 50)
    m = study_b.error_metrics(t, p)
    assert np.isclose(m["r2"], r2_score(t, p)) and np.isclose(m["rmse"] ** 2, m["mse"])


def test_persistence_notebook_path_gives_ac6_and_keeps_other_rows(out_cfg):
    """SS1, AC6, MT2: the persistence rows are added; the as-run rows of other models stay."""
    cfg = out_cfg
    as_run = pd.DataFrame([{"model": "lstm", "family": "deep_learning", "interval_min": 2, "n_rows": 2516,
                            "mse": 0.3546, "rmse": 0.5955, "mae": 0.476, "r2": 0.96, "source": "as-run",
                            "run_id": "asrun_lstm", "timestamp_utc": "2026-08-22T15:25:38Z"}])
    io.write_sampling_test_metrics(cfg, as_run)
    run = io.start_run(cfg, "persistence", study="B")
    data = study_b.load_splits(cfg)
    results = {k: (s.y[1:], s.y[:-1]) for k, s in data.test.items()}
    acceptance.check_ac6({k: study_b.error_metrics(*pair)["mse"] for k, pair in results.items()})
    out = study_b.save_outputs(cfg, run, test=results, source=study_b.SOURCE_NEW)
    written = io.read_table(metrics_file(cfg, "sampling_test"), io.STUDY_B_TEST)
    assert len(written) == 6 and set(written["source"]) == {"as-run", "new"}
    assert written.loc[written["model"] == "persistence", "n_rows"].tolist() == [2516, 1258, 838, 629, 503]
    assert set(out) == {"test"}
    from common.paths import manifests_dir
    manifest = json.loads(next(manifests_dir(cfg).glob("*.json")).read_text(encoding="utf-8"))
    assert manifest["study"] == "B" and manifest["seed"] is None


def test_fit_rows_are_train_and_val_only(out_cfg):
    run = io.start_run(out_cfg, "lstm", study="B")
    rows = study_b.fit_rows(out_cfg, run, {"train": ([1.0, 2.0], [1.0, 2.5]), "val": ([1.0], [1.5])}, "rerun")
    assert list(rows["split"]) == ["train", "val"] and list(rows["n_rows"]) == [2, 1]
    with pytest.raises(ValueError, match="Unknown split"):
        study_b.fit_rows(out_cfg, run, {"test": ([1.0], [1.0])}, "rerun")


# --- spec v2: AR and ARIMA in Study B (V2-SB2 .. V2-SB6) -------------------------------------

def _v2_files(cfg):
    data = study_b.load_splits(cfg)
    return data, {"train": data.train, "val": data.val, **{k: data.test[k] for k in sorted(data.test)}}


def test_v2_settings_repeat_study_a(real_cfg):
    """AC-V2-4: the Study B entries repeat the Study A specification."""
    acceptance.check_ac_v2_4(real_cfg, ("ar", "arima"))
    assert real_cfg.study_b.models.ar.family == real_cfg.study_b.models.arima.family == "statistical"


def test_v2_ar_one_step_equals_statsmodels_and_counts(real_cfg):
    """AC-V2-1, AC-V2-3: AR(5) fitted on the training file; one step inside every file."""
    from common import baselines
    s = real_cfg.study_b.models.ar.settings
    data, files = _v2_files(real_cfg)
    p = baselines.fit_ar(data.train.y, s.lags, s.trend)
    pairs = {}
    for key, series in files.items():
        pairs[key] = study_b.one_step_ar(series.y, p, s.lags, s.trend, s.first_scored_row)
        acceptance.check_ac_v2_1(series.y, p, s.lags, s.trend, s.first_scored_row, pairs[key][1], key)
        assert np.array_equal(pairs[key][0], np.asarray(series.y)[s.first_scored_row:])
    acceptance.check_ac_v2_3(pairs, "ar")


def test_v2_arima_one_step_equals_statsmodels(real_cfg):
    """AC-V2-2: the filtered-state one-step forecasts equal statsmodels filter().predict.
    The parameters are fitted on the validation file here only to keep the test fast."""
    from common import baselines
    s = real_cfg.study_b.models.arima.settings
    data, files = _v2_files(real_cfg)
    p = baselines.fit_state_space(data.val.y, s)
    for key in ("val", 4, 10):
        y = files[key].y
        t, f = study_b.one_step_state_space(y, p, s, s.first_scored_row)
        acceptance.check_ac_v2_2(y, p, s, s.first_scored_row, f, str(key))
        assert t.size == len(y) - s.first_scored_row


def test_v2_first_scored_row_must_cover_the_lags():
    with pytest.raises(ValueError, match="too few observed lags"):
        study_b.one_step_ar(np.arange(20.0), np.zeros(6), 5, "c", 4)


def test_v2_parameters_go_to_models_study_b(out_cfg):
    """V2-SB5: save_final_parameters(study="b") writes models/studyB/<model>/parameters.json."""
    run = io.start_run(out_cfg, "ar", study="B")
    path = io.save_final_parameters(out_cfg, run, ["const", "y.L1"], np.array([1.0, 0.5]), study="b",
                                    fitted_on="sampling/2min_train.csv, rows 0-5031")
    assert path.parent.name == "ar" and path.parent.parent.name == out_cfg.paths.model_subdirs.study_b
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["fitted_on_rows"].startswith("sampling/2min_train.csv") and payload["parameters"]["y.L1"] == 0.5
