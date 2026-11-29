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
