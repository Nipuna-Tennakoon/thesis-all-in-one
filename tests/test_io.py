"""Tests for common/io.py: shared metric CSVs are updated, not overwritten (spec MT2)."""
from __future__ import annotations

import pandas as pd
import pytest

from common import io


def _rows(model: str, intervals, mse: float, source: str = "as-run") -> pd.DataFrame:
    return pd.DataFrame([{
        "model": model, "family": "deep_learning", "interval_min": i, "n_rows": 100 + i,
        "mse": mse, "rmse": mse ** 0.5, "mae": mse / 2, "r2": 0.9, "source": source,
        "run_id": f"run_{model}", "timestamp_utc": "2026-11-29T00:00:00Z"} for i in intervals])


def test_first_write_creates_the_file_in_column_order(tmp_path):
    path = tmp_path / "results" / "sampling_test_metrics.csv"
    rows = _rows("lstm", [10, 2], 0.5)[list(reversed(io.STUDY_B_TEST.columns))]  # any order in
    io.upsert_rows(path, rows, io.STUDY_B_TEST)
    written = pd.read_csv(path)
    assert list(written.columns) == list(io.STUDY_B_TEST.columns)
    assert list(written["interval_min"]) == [2, 10]  # sorted by key, numerically
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]  # no temp or lock file
    assert b"\r\n" not in path.read_bytes()  # same line endings on every machine


def test_update_replaces_only_rows_with_the_same_key(tmp_path):
    path = tmp_path / "m.csv"
    io.upsert_rows(path, pd.concat([_rows("lstm", [2, 4], 0.5), _rows("gru", [2, 4], 0.7)]),
                   io.STUDY_B_TEST)
    io.upsert_rows(path, _rows("lstm", [2], 9.0, source="rerun"), io.STUDY_B_TEST)
    written = io.read_table(path, io.STUDY_B_TEST).set_index(["model", "interval_min"])
    assert len(written) == 4
    assert written.loc[("lstm", 2), "mse"] == 9.0 and written.loc[("lstm", 2), "source"] == "rerun"
    assert written.loc[("lstm", 4), "mse"] == 0.5  # same model, other key: kept
    assert written.loc[("gru", 2), "mse"] == 0.7  # other model: kept


def test_text_columns_keep_leading_zeros(tmp_path):
    path = tmp_path / "fold.csv"
    row = pd.DataFrame([{"model": "lstm", "family": "deep_learning", "fold": 1, "h": 1,
                         "split": "val", "mse": 1.0, "rmse": 1.0, "mae": 1.0, "run_id": "0123456"}])
    io.upsert_rows(path, row, io.FOLD)
    io.upsert_rows(path, row.assign(h=2), io.FOLD)  # reads the file back once
    assert list(io.read_table(path, io.FOLD)["run_id"]) == ["0123456", "0123456"]


def test_wrong_columns_are_rejected_and_the_file_is_untouched(tmp_path):
    path = tmp_path / "m.csv"
    io.upsert_rows(path, _rows("lstm", [2], 0.5), io.STUDY_B_TEST)
    before = path.read_bytes()
    with pytest.raises(ValueError, match=r"missing \['r2'\]"):
        io.upsert_rows(path, _rows("gru", [2], 0.7).drop(columns="r2"), io.STUDY_B_TEST)
    with pytest.raises(ValueError, match=r"unexpected \['extra'\]"):
        io.upsert_rows(path, _rows("gru", [2], 0.7).assign(extra=1), io.STUDY_B_TEST)
    assert path.read_bytes() == before


def test_existing_file_with_other_columns_is_not_touched(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("model,mse\nlstm,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        io.upsert_rows(path, _rows("gru", [2], 0.7), io.STUDY_B_TEST)
    assert path.read_text(encoding="utf-8") == "model,mse\nlstm,1.0\n"


def test_repeated_key_in_new_rows_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="repeat a key"):
        io.upsert_rows(tmp_path / "m.csv", _rows("lstm", [2, 2], 0.5), io.STUDY_B_TEST)
    assert not (tmp_path / "m.csv").exists()


def test_a_held_lock_blocks_the_write(tmp_path):
    path = tmp_path / "m.csv"
    (tmp_path / ".m.csv.lock").write_text("12345\n", encoding="utf-8")
    with pytest.raises(TimeoutError, match="delete the lock file"):
        with io._file_lock(path, timeout_s=0.3):
            pass
    assert not path.exists()


# --- forecasts, run record, Drive copy (RP1, RP3, TR3, DL6) ----------------------------------

@pytest.fixture
def out_cfg(tmp_path, monkeypatch, real_cfg):
    """The real config, with every output folder redirected into tmp_path."""
    import common.paths as paths
    monkeypatch.setattr(paths, "results_dir", lambda cfg: tmp_path / "results")
    monkeypatch.setattr(paths, "models_dir", lambda cfg: tmp_path / "models")
    return real_cfg


def _frame(cfg, model="persistence", split="test"):
    import numpy as np
    from common.data import load_study_a, split_by_name
    from common.windows import eval_origins, target_windows
    series = load_study_a(cfg)
    origins = eval_origins(split_by_name(cfg, split), cfg.study_a.horizon)
    truth = target_windows(series.y, origins, cfg.study_a.horizon)
    pred = np.repeat(series.y[origins][:, None], cfg.study_a.horizon, axis=1)
    return io.forecast_frame(cfg, model, split, origins, series.time, truth, pred), series


def test_forecast_file_round_trip(out_cfg):
    """RP1: the long format, one file per model, identical bytes for identical forecasts."""
    frame, _ = _frame(out_cfg)
    assert list(frame.columns) == list(io.FORECAST_COLUMNS) and len(frame) == 1147 * 6
    first = frame.iloc[0]
    assert (first["origin_time"], first["h"], first["lead_min"], first["seed"]) == ("2024-09-02 06:30:00", 1, 10, 2021)
    path = io.save_forecasts(out_cfg, "persistence", frame)
    assert path.name == "persistence.csv.gz" and path.parent.name == "studyA"
    before = path.read_bytes()
    io.save_forecasts(out_cfg, "persistence", frame)
    assert path.read_bytes() == before  # no time stamp in the gzip header
    back = io.read_forecasts(out_cfg, "persistence")
    pd.testing.assert_frame_equal(back, frame, check_dtype=False)
    with pytest.raises(ValueError, match="not only"):
        io.save_forecasts(out_cfg, "lstm", frame)
    with pytest.raises(ValueError, match="Unexpected splits"):
        io.save_forecasts(out_cfg, "persistence", frame.assign(split="train"))  # RP1: F1..F5 | test


def test_manifest_records_what_rp3_asks_for(out_cfg):
    """RP3, CF5, TR5, RP7, DL3."""
    import json
    _, series = _frame(out_cfg)
    run = io.start_run(out_cfg, "persistence")
    run.add_data_file(series.file)
    with run.timer("forecast test"):
        pass
    run.note(param_count=0)
    path = run.write_manifest()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert path.stem == run.run_id and run.run_id.endswith("_A_persistence")
    assert manifest["config"]["sha256"] == out_cfg.sha256 and manifest["config"]["text"] == out_cfg.text
    assert manifest["settings"]["study_a"]["lookback"] == 72 and manifest["seed"] == 2021
    assert manifest["data_files"][0]["sha256"] == manifest["data_files"][0]["expected_sha256"]
    assert manifest["data_files"][0]["source"] == "local"
    assert "forecast test" in manifest["timings_s"] and manifest["notes"]["param_count"] == 0
    assert len(manifest["git"]["commit"]) == 40 and manifest["environment"]["pip_freeze"]
    assert manifest["environment"]["libraries"]["numpy"]
    assert set(run.fields) == {"run_id", "timestamp_utc", "config_sha256", "commit"}


def test_seeds_repeat_the_same_draws():
    """TR3."""
    import random
    import numpy as np
    io.set_seeds(2021)
    first = (random.random(), np.random.rand())
    io.set_seeds(2021)
    assert (random.random(), np.random.rand()) == first


def test_drive_copy_merges_only_this_runs_rows(out_cfg, tmp_path, monkeypatch):
    """DL6, MT2: a stale row in a clone cannot overwrite a newer row on Drive."""
    import common.paths as paths
    drive = tmp_path / "drive"
    drive.mkdir()
    monkeypatch.setenv("THESIS_DRIVE_ROOT", str(drive))
    run = io.start_run(out_cfg, "lstm")
    local_csv = paths.metrics_file(out_cfg, "sampling_test")
    stale = _rows("gru", [2], 0.9).assign(run_id="old_run")
    io.upsert_rows(local_csv, pd.concat([_rows("lstm", [2, 4], 0.5).assign(run_id=run.run_id), stale]),
                   io.STUDY_B_TEST)
    drive_csv = drive / "MSC Research Thesis" / "results" / local_csv.name
    io.upsert_rows(drive_csv, _rows("gru", [2], 0.3).assign(run_id="newer_run"), io.STUDY_B_TEST)
    other = paths.results_dir(out_cfg) / "figures" / "chart.png"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"png")

    assert io.export_to_drive(out_cfg, [local_csv, other], run) == []  # not in Colab: no copy
    copied = io.export_to_drive(out_cfg, [local_csv, other], run, only_in_colab=False)
    assert (drive / "MSC Research Thesis" / "results" / "figures" / "chart.png").read_bytes() == b"png"
    on_drive = io.read_table(drive_csv, io.STUDY_B_TEST).set_index(["model", "interval_min"])
    assert len(copied) == 2 and len(on_drive) == 3
    assert on_drive.loc[("gru", 2), "run_id"] == "newer_run"  # the clone's stale gru row did not win
    assert set(on_drive.loc["lstm", "run_id"]) == {run.run_id}
