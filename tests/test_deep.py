"""Tests for common/deep.py (spec PP1, FT5, FT6, TR1, TR2, MO1, AC3, AC5). The training tests
need PyTorch or Keras and are skipped where they are not installed (e.g. the CPU .venv)."""
from __future__ import annotations

import numpy as np
import pytest

from common import deep
from common.data import load_study_a, study_a_splits


@pytest.fixture(scope="module")
def y(real_cfg):
    return load_study_a(real_cfg).y


def test_training_data_comes_from_the_training_rows_only(real_cfg, y):
    """FT5, FT10, AC3, AC5: 768k - 77 samples in fold k, all inside the training rows."""
    a = real_cfg.study_a
    for split in study_a_splits(real_cfg):
        y_train = y[: split.train_end]
        scaler = deep.fit_scaler(y_train)
        x, t = deep.training_data(y_train, scaler, a.lookback, a.horizon)
        assert x.shape == (split.train_end - 77, 72) and t.shape == (split.train_end - 77, 6)
        assert x.dtype == np.float32 and 0 <= x.min() and x.max() <= 1
        # the last target is the last training row (scaled)
        assert np.isclose(t[-1, -1], scaler.transform(y_train[-1:])[0])
    assert x.shape[0] == 4531


def test_predict_uses_the_inputs_up_to_each_origin(real_cfg, y):
    """FT1: a 'model' that returns its last input repeated gives persistence in degrees C."""
    scaler = deep.fit_scaler(y[:768])
    trained = deep.Trained("torch", None, scaler, {"loss": [0.0]}, 0,
                           lambda x: np.repeat(x[:, -1:], 6, axis=1).astype("float64"))
    origins = np.array([767, 1000, 1529])
    assert np.allclose(deep.predict(trained, y, origins, 72), np.repeat(y[origins][:, None], 6, axis=1))


def test_torch_schedules_follow_the_as_run_rules():
    """TR2: halving every epochs // divisor epochs; StepLR per epoch; OneCycle per batch."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    x, t = rng.random((100, 72), dtype=np.float32), rng.random((100, 6), dtype=np.float32)
    base = {"learning_rate": 1e-3, "batch_size": 32}
    halving = deep.train_torch(torch.nn.Linear(72, 6), x, t, {**base, "lr_schedule": "halving",
                               "lr_decay_factor": 0.5, "lr_decay_divisor": 3, "grad_clip_norm": 1.0}, 9, "cpu")
    assert np.allclose(halving["lr_at_epoch_start"], [1e-3] * 3 + [5e-4] * 3 + [2.5e-4] * 3)
    step = deep.train_torch(torch.nn.Linear(72, 6), x, t, {**base, "lr_schedule": "step_lr",
                            "lr_step_epochs": 1, "lr_gamma": 0.95}, 3, "cpu")
    assert np.allclose(step["lr_at_epoch_start"], [1e-3, 9.5e-4, 9.025e-4])
    onecycle = deep.train_torch(torch.nn.Linear(72, 6), x, t, {**base, "lr_schedule": "onecycle",
                                "pct_start": 0.3}, 4, "cpu")
    assert len(onecycle["loss"]) == 4 and all(np.isfinite(onecycle["loss"]))
    with pytest.raises(ValueError, match="Unknown lr_schedule"):
        deep.train_torch(torch.nn.Linear(72, 6), x, t, {**base, "lr_schedule": "cosine"}, 1, "cpu")


def test_training_is_repeatable_with_the_seed():
    """TR3: the same seed gives the same weights on the CPU."""
    torch = pytest.importorskip("torch")
    from common import io
    rng = np.random.default_rng(0)
    x, t = rng.random((64, 72), dtype=np.float32), rng.random((64, 6), dtype=np.float32)
    spec = {"learning_rate": 1e-3, "batch_size": 16, "lr_schedule": "constant"}
    runs = []
    for _ in range(2):
        io.set_seeds(2021)
        model = torch.nn.Sequential(torch.nn.Linear(72, 8), torch.nn.ReLU(), torch.nn.Linear(8, 6))
        runs.append(deep.train_torch(model, x, t, spec, 2, "cpu")["loss"])
    assert runs[0] == runs[1]
