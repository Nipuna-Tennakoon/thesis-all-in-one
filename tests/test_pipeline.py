"""End to end through common/study_a.py for persistence, written into a temporary results
folder: splits -> origins -> forecasts (RP1) -> metric CSVs (MT1-MT4) -> manifest (RP3),
then AC1b from the written CSVs, AC4 and AC9. This is the path of the step-2 notebooks."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from common import acceptance, baselines, io, metrics, study_a
from common.data import load_study_a
from common.paths import metrics_file


@pytest.fixture
def out_cfg(tmp_path, monkeypatch, real_cfg):
    import common.paths as paths
    monkeypatch.setattr(paths, "results_dir", lambda cfg: tmp_path / "results")
    monkeypatch.setattr(paths, "models_dir", lambda cfg: tmp_path / "models")
    return real_cfg


def _persistence_run(cfg, model="persistence"):
    run = io.start_run(cfg, model)
    series = load_study_a(cfg)
    run.add_data_file(series.file)
    horizon = cfg.study_a.horizon
    forecasts = study_a.rolling_origin(
        cfg, series, run, predict=lambda state, y, origins: baselines.persistence(y, origins, horizon))
    return run, series, forecasts


def test_persistence_end_to_end(out_cfg):
    cfg = out_cfg
    run, series, forecasts = _persistence_run(cfg)
    assert forecasts.states == {name: None for name in ("F1", "F2", "F3", "F4", "F5", "test")}
    # ME6: training origins t = 239 .. 768k - 7 in fold k
    counts = forecasts.training.groupby("split")["origin_time"].nunique().to_dict()
    assert counts == {f"F{k}": 768 * k - 6 - 239 for k in range(1, 6)}
    acceptance.check_ac1b(metrics.per_horizon(forecasts.evaluation))     # before any write

    outputs = study_a.save_outputs(cfg, run, series, forecasts)
    assert outputs.drive_copies == []  # not in Colab
    # AC1b again, from the written CSVs
    test_rows = io.read_table(metrics_file(cfg, "test"), io.STUDY_A_TEST)
    assert test_rows.sort_values("h")["mse"].round(4).tolist() == list(acceptance.AC1B_MSE["test"])
    assert set(test_rows["n_origins"]) == {1147} and set(test_rows["study"]) == {"A"}
    fold_rows = io.read_table(metrics_file(cfg, "fold"), io.FOLD)
    val = fold_rows[fold_rows["split"] == "val"]
    for fold in range(1, 6):
        assert (val[val["fold"] == fold].sort_values("h")["mse"].round(4).tolist()
                == list(acceptance.AC1B_MSE[f"F{fold}"]))
    assert len(fold_rows[fold_rows["split"] == "train"]) == 5 * cfg.study_a.horizon
    # the training forecasts are not saved (user decision 2026-11-29); only RP1's file is
    assert [p.name for p in outputs.forecasts_file.parent.iterdir()] == ["persistence.csv.gz"]
    manifest = json.loads(outputs.manifest.read_text(encoding="utf-8"))
    assert manifest["run_id"] == run.run_id and "forecast test" in manifest["timings_s"]
    assert manifest["notes"]["inference_s_per_origin"] >= 0
    tables = study_a.summary_tables(cfg, outputs)
    assert len(tables["test"]) == 7 and len(tables["folds"]) == 12


def test_a_run_replaced_after_training_saves_nothing(out_cfg, tmp_path):
    """RP3: a `run` replaced by another model's setup cell must not file these results under it."""
    from common import deep
    cfg = out_cfg
    _, series, forecasts = _persistence_run(cfg)
    other = io.start_run(cfg, "transformer")                 # another notebook's setup cell
    with pytest.raises(RuntimeError, match="`run` was replaced after training"):
        study_a.save_outputs(cfg, other, series, forecasts, export=False)
    trained = deep.Trained("torch", None, None, {"loss": [1.0]}, 0, lambda x: x, run_id="earlier_run")
    with pytest.raises(RuntimeError, match="`run` was replaced after training"):
        deep.save_final(cfg, other, trained)
    assert not (tmp_path / "results").exists() and not (tmp_path / "models").exists()


def test_a_second_model_keeps_the_first_models_rows(out_cfg):
    """MT2: each notebook replaces only its own rows; AC4 holds across the two models."""
    cfg = out_cfg
    run, series, forecasts = _persistence_run(cfg)
    study_a.save_outputs(cfg, run, series, forecasts)
    ma = io.start_run(cfg, "ma")
    ma_forecasts = study_a.rolling_origin(
        cfg, series, ma, predict=lambda state, y, origins: baselines.moving_average(y, origins, 6, 4))
    study_a.save_outputs(cfg, ma, series, ma_forecasts)
    test_rows = io.read_table(metrics_file(cfg, "test"), io.STUDY_A_TEST)
    assert sorted(set(test_rows["model"])) == ["ma", "persistence"] and len(test_rows) == 12
    assert set(test_rows.loc[test_rows["model"] == "persistence", "run_id"]) == {run.run_id}
    metrics.check_common_origins({m: io.read_forecasts(cfg, m) for m in ("persistence", "ma")})


def test_fit_sees_only_the_training_rows_and_predict_only_up_to_the_last_origin(out_cfg):
    """SP3, SP4, FT1, FT8: what the model functions receive."""
    cfg = out_cfg
    seen = []

    def fit(y_train, split):
        seen.append(("fit", split.name, len(y_train), split.train_end))
        return float(y_train[-1])

    def predict(state, y, origins):
        seen.append(("predict", len(y), int(origins.max())))
        return baselines.persistence(y, origins, cfg.study_a.horizon)

    run = io.start_run(cfg, "persistence")
    series = load_study_a(cfg)
    forecasts = study_a.rolling_origin(cfg, series, run, predict, fit=fit)
    fits = [s for s in seen if s[0] == "fit"]
    assert [(name, n) for _, name, n, end in fits if n == end] == [
        ("F1", 768), ("F2", 1536), ("F3", 2304), ("F4", 3072), ("F5", 3840), ("test", 4608)]
    assert all(n == last + 1 for kind, n, last in (s for s in seen if s[0] == "predict"))
    assert forecasts.states["test"] == series.y[4607]
    assert {"fit F1", "fit test", "forecast test"} <= set(run.timings_s)


def test_ar_run_saves_its_final_parameters(out_cfg, tmp_path):
    """MO1: the final statistical model is its parameters fitted on all development rows."""
    cfg, spec = out_cfg, out_cfg.models.ar
    run = io.start_run(cfg, "ar")
    series = load_study_a(cfg)
    forecasts = study_a.rolling_origin(
        cfg, series, run,
        predict=lambda params, y, origins: baselines.ar_forecasts(y, origins, 6, params, spec.lags, spec.trend),
        fit=lambda y_train, split: baselines.fit_ar(y_train, spec.lags, spec.trend))
    names = baselines.ar_param_names(spec.lags, spec.trend)
    path = io.save_final_parameters(cfg, run, names, forecasts.states["test"])
    outputs = study_a.save_outputs(cfg, run, series, forecasts, extra_files=[path])
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert path == tmp_path / "models" / "studyA" / "ar" / "parameters.json"
    assert list(saved["parameters"]) == ["const", "y.L1", "y.L2", "y.L3", "y.L4", "y.L5"]
    assert np.allclose(list(saved["parameters"].values()), baselines.fit_ar(series.y[:4608], 5, "c"))
    assert saved["fitted_on_rows"] == "0-4607" and saved["run_id"] == run.run_id
    assert len(outputs.fold_rows) == 60 and set(outputs.fold_rows["family"]) == {"statistical"}


def test_fit_warnings_are_printed_and_kept_for_the_manifest(out_cfg, capsys):
    """TR5, MD6: e.g. a convergence warning of a SARIMA fit stays on record."""
    import warnings
    cfg = out_cfg

    def fit(y_train, split):
        if split.name == "F2":
            warnings.warn("optimisation did not converge", UserWarning)
            warnings.warn("optimisation did not converge", UserWarning)  # repeated: kept once
        return None

    run = io.start_run(cfg, "persistence")
    study_a.rolling_origin(cfg, load_study_a(cfg), run,
                           lambda state, y, origins: baselines.persistence(y, origins, 6), fit=fit)
    assert run.notes["fit_warnings"] == {"F2": ["UserWarning: optimisation did not converge"]}
    assert "F2 fit: UserWarning: optimisation did not converge" in capsys.readouterr().out


def test_wrong_forecasts_stop_the_run(out_cfg):
    cfg = out_cfg
    run = io.start_run(cfg, "persistence")
    series = load_study_a(cfg)
    with pytest.raises(ValueError, match="shape"):
        study_a.rolling_origin(cfg, series, run, lambda state, y, origins: np.zeros((len(origins), 5)))
    with pytest.raises(ValueError, match="not finite"):
        study_a.rolling_origin(cfg, series, run, lambda state, y, origins: np.full((len(origins), 6), np.nan))


def test_ac4_rejects_a_missing_or_extra_origin(real_cfg):
    series = load_study_a(real_cfg)
    run = io.start_run(real_cfg, "persistence")
    frame = study_a.rolling_origin(
        real_cfg, series, run, lambda state, y, origins: baselines.persistence(y, origins, 6),
        train_error=False).evaluation
    metrics.check_origin_set(frame, real_cfg, series.time)
    with pytest.raises(AssertionError, match="1 missing"):
        metrics.check_origin_set(frame.iloc[1:], real_cfg, series.time)
    extra = frame.iloc[:1].assign(origin_time="2024-09-10 06:30:00")
    with pytest.raises(AssertionError, match="1 extra"):
        metrics.check_origin_set(pd.concat([frame, extra]), real_cfg, series.time)
