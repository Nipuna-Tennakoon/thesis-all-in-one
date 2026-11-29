"""Tests for common/analysis.py on a synthetic round: all 16 models written through the real
pipeline (study_a.rolling_origin / save_outputs) into a temporary results folder, then the
checks, tests and tables of the two analysis notebooks (PL1-PL3, ST1, ST3, ME7)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from common import analysis, baselines, io, study_a
from common.data import load_study_a


@pytest.fixture(scope="module")
def round_cfg(tmp_path_factory, real_cfg):
    import common.paths as paths
    root = tmp_path_factory.mktemp("round")
    patch = pytest.MonkeyPatch()
    patch.setattr(paths, "results_dir", lambda cfg: root / "results")
    patch.setattr(paths, "models_dir", lambda cfg: root / "models")
    series = load_study_a(real_cfg)
    for i, model in enumerate(real_cfg.scoring.test_models):
        rng = np.random.default_rng(i)
        noise = 0.0 if model == "persistence" else 0.3 + 0.1 * i

        def predict(state, y, origins, noise=noise, rng=rng):
            base = baselines.persistence(y, origins, 6)
            # 'arima' shrinks towards the mean, so it beats persistence; the others add noise
            if model == "arima":
                return base * 0.9 + y.mean() * 0.1
            return base + rng.normal(0, noise, base.shape)

        run = io.start_run(real_cfg, model)
        run.note(param_count=10 * i)
        forecasts = study_a.rolling_origin(real_cfg, series, run, predict,
                                           train_error=real_cfg.models[model].family != "foundation")
        study_a.save_outputs(real_cfg, run, series, forecasts)
    yield real_cfg
    patch.undo()


def test_completeness_and_recompute_checks(round_cfg):
    test, fold = analysis.study_a_tables(round_cfg)                        # PL3
    assert len(test) == 16 * 6
    assert len(fold[(fold["model"] == "timesfm") & (fold["split"] == "train")]) == 0
    forecasts = analysis.study_a_forecasts(round_cfg, test, fold)          # AC4, AC9
    assert len(forecasts) == 16


def test_incomplete_files_are_named(round_cfg, monkeypatch):
    from common.paths import metrics_file
    test = io.read_table(metrics_file(round_cfg, "test"), io.STUDY_A_TEST)
    original = metrics_file(round_cfg, "test").read_bytes()
    io.atomic_write_csv(test[~((test["model"] == "gru") & (test["h"] == 3))], metrics_file(round_cfg, "test"))
    try:
        with pytest.raises(AssertionError, match="gru has h"):
            analysis.study_a_tables(round_cfg)
    finally:
        metrics_file(round_cfg, "test").write_bytes(original)


def test_dm_table_and_objective2_choice(round_cfg):
    test, fold = analysis.study_a_tables(round_cfg)
    forecasts = analysis.study_a_forecasts(round_cfg, test, fold)
    dm = analysis.dm_table(round_cfg, forecasts, test)
    assert set(dm["h"]) == set(range(1, 7))
    one = dm[dm["h"] == 1]
    assert not one.duplicated(["model_a", "model_b"]).any()
    # the Holm family is the horizon: adjusted >= raw, and within [0, 1]
    assert (dm["p_holm"] >= dm["p_value"] - 1e-12).all() and dm["p_holm"].max() <= 1
    arima_vs_p = one[(one["model_a"] == "arima") & (one["model_b"] == "persistence")].iloc[0]
    assert arima_vs_p["mean_loss_diff"] < 0
    runs = analysis.manifests(round_cfg, test)
    choice = analysis.objective2_choice(round_cfg, forecasts, test, dm, runs)
    assert choice["candidates"] == ["arima"] and choice["recommended"] == "arima"


def test_fold_tests_and_tables(round_cfg):
    test, fold = analysis.study_a_tables(round_cfg)
    scores = analysis.fold_val_mse(round_cfg, fold, 1)
    assert len(scores) == 16 and all(len(v) == 5 for v in scores.values())
    result = analysis.fold_tests(scores, 0.05)
    assert result["paired_t_p_matrix"].shape == (16, 16) and len(result["paired_t"]) == 120
    assert len(result["wilcoxon_holm"]) == 15
    t61 = analysis.cv_table(round_cfg, fold, ("baseline", "statistical"))
    assert list(t61["model"]) == ["Persistence", "MA", "AR", "ARIMA", "SARIMA"]
    t62 = analysis.cv_table(round_cfg, fold, ("deep_learning", "foundation"))
    assert t62.loc[t62["model"] == "TimesFM", "train_mse_h1"].iloc[0] == "-"
    table = analysis.test_table(round_cfg, test)
    assert np.allclose(table.loc[table["model"] == "persistence", "skill_pct"], 0)
    params = analysis.parameter_table(round_cfg, analysis.manifests(round_cfg, test))
    assert len(params) == 16 and params["param_count"].tolist() == [10 * i for i in range(16)]
    path = analysis.save_table(round_cfg, table, "demo")
    assert pd.read_csv(path).shape[0] == len(table)
