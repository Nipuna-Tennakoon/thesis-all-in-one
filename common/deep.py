"""The nine trained Study A models: training samples, scaling, training loops and the final
model files (spec PP1, PP2, FT5, FT6, TR1-TR5, MD2, MD7, MO1, AC3, AC5).

A trained-model notebook defines `build_model()` (a fresh, untrained network that maps a
batch of L scaled inputs to H scaled outputs) and then:

    def fit(y_train, split):                       # once per fold and once on development
        trained = deep.fit_torch(cfg, spec, y_train, build_model)      # or deep.fit_keras
        deep.note_fit(run, split, trained)                              # TR5
        return trained

    def predict(trained, y, origins):              # FT1: inputs y[t-L+1] .. y[t] only
        return deep.predict(trained, y, origins, L)

    forecasts = study_a.rolling_origin(cfg, series, run, predict, fit=fit)
    final_files = deep.save_final(cfg, run, forecasts.states["test"])  # MO1

What every trained model shares (MD7, TR1, TR2, FT6):
- min-max scaling fitted on the training rows only (PP1, AC5); forecasts back to degrees C;
- training samples t = L-1 .. n_train-1-H from the training rows only (FT5, AC3);
- H outputs, MSE averaged equally over them (FT6), Adam, 200 epochs, final weights, no
  early stopping, validation never used (TR1);
- mini-batches taken in order, never shuffled (MD7);
- the learning-rate schedule and gradient clipping of the model's section, as run (TR2).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from common.scaling import MinMaxScaler
from common.windows import check_targets_inside, input_windows, target_windows, train_origins

if TYPE_CHECKING:  # type hints only
    from collections.abc import Mapping

    from common.config import Config
    from common.data import Split
    from common.io import Run

PREDICT_BATCH = 4096  # windows per forward pass at prediction time; does not change the values


@dataclass
class Trained:
    """One fitted model with its scaler (PP1) and training record (TR5)."""
    framework: str                                   # "keras" or "torch"
    model: Any
    scaler: MinMaxScaler
    history: dict[str, list[float]]                  # training loss per epoch (scaled MSE)
    param_count: int                                 # trainable parameters (TR5)
    predict_scaled: Callable[[np.ndarray], np.ndarray]   # (n, L) scaled -> (n, H) scaled
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. the Hybrid's residual ARIMA
    run_id: str = ""                                 # RP3: the run it was fitted in (set by note_fit)


# --- data (PP1, FT5, AC3, AC5) ---------------------------------------------------------------

def fit_scaler(y_train: np.ndarray) -> MinMaxScaler:
    """spec PP1, AC5: min-max fitted on the training rows only, and checked against them."""
    scaler = MinMaxScaler.fit(y_train)
    scaler.check_fitted_on(y_train)                                   # AC5
    return scaler


def training_data(y_train: np.ndarray, scaler: MinMaxScaler, lookback: int,
                  horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """spec FT5, FT6: inputs (n, L) and targets (n, H), scaled, float32, from the training rows.

    Origins t = L-1 .. n_train-1-H give n_train - L - H + 1 samples; AC3 checks that no
    target reaches the first validation (or test) row.
    """
    n_train = len(y_train)
    origins = train_origins(n_train, lookback, horizon)
    check_targets_inside(origins, horizon, 0, n_train)               # AC3
    scaled = scaler.transform(y_train)
    return (input_windows(scaled, origins, lookback).astype("float32"),
            target_windows(scaled, origins, horizon).astype("float32"))


def predict(trained: Trained, y: np.ndarray, origins: np.ndarray, lookback: int) -> np.ndarray:
    """spec FT1, FT6, PP1: the H-step forecasts in degrees C from the L inputs up to each origin."""
    inputs = trained.scaler.transform(input_windows(np.asarray(y, dtype="float64"), origins, lookback))
    return trained.scaler.inverse(trained.predict_scaled(inputs.astype("float32")))


def note_fit(run: Run, split: Split, trained: Trained) -> None:
    """spec TR5: parameter count and the last training loss of each fit, for the manifest."""
    trained.run_id = run.run_id                                                       # RP3
    run.note(param_count=trained.param_count)
    run.notes.setdefault("final_train_loss_scaled", {})[split.name] = trained.history["loss"][-1]
    print(f"{split.name}: {trained.param_count:,} trainable parameters; training loss "
          f"{trained.history['loss'][0]:.6f} (epoch 1) -> {trained.history['loss'][-1]:.6f} "
          f"(epoch {len(trained.history['loss'])})")


# --- Keras: LSTM, GRU, the Hybrid's LSTM (MD7) -------------------------------------------------

def fit_keras(cfg: Config, spec: Mapping, y_train: np.ndarray, build_model: Callable[[], Any]) -> Trained:
    """spec MD7, TR1, FT6: compile with Adam(learning_rate) and MSE, train all epochs in order.

    `build_model()` returns an uncompiled Keras model with input shape (L, 1) and H outputs.
    """
    import keras
    _check_training(cfg)
    if spec["lr_schedule"] != "constant":
        raise ValueError(f"Keras models run with a constant learning rate; got {spec['lr_schedule']!r}.")
    a = cfg.study_a
    scaler = fit_scaler(y_train)
    x, y = training_data(y_train, scaler, a.lookback, a.horizon)
    model = build_model()
    model.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=spec["learning_rate"]))
    history = model.fit(x[..., None], y, epochs=cfg.training.epochs, batch_size=spec["batch_size"],
                        shuffle=cfg.training.shuffle, verbose=0)
    count = int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))

    def predict_scaled(inputs: np.ndarray) -> np.ndarray:
        return np.asarray(model.predict(inputs[..., None], batch_size=PREDICT_BATCH, verbose=0),
                          dtype="float64").reshape(len(inputs), -1)

    return Trained("keras", model, scaler, {"loss": [float(v) for v in history.history["loss"]]},
                   count, predict_scaled)


# --- PyTorch: Transformer, N-BEATS, DLinear, PatchTST, TimeMixer, AUNet (MD7) ---------------

def torch_device():
    """The GPU if there is one, else the CPU."""
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fit_torch(cfg: Config, spec: Mapping, y_train: np.ndarray, build_model: Callable[[], Any],
              device=None) -> Trained:
    """spec MD7, TR1, TR2, FT6: train a fresh network (TR4) for all epochs and keep the final
    weights. `build_model()` returns a torch module mapping (batch, L) to (batch, H)."""
    import torch
    _check_training(cfg)
    a = cfg.study_a
    device = device or torch_device()
    scaler = fit_scaler(y_train)
    x, y = training_data(y_train, scaler, a.lookback, a.horizon)
    model = build_model().to(device)
    history = train_torch(model, x, y, spec, cfg.training.epochs, device)
    count = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    def predict_scaled(inputs: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(inputs), PREDICT_BATCH):
                batch = torch.from_numpy(inputs[start: start + PREDICT_BATCH]).to(device)
                out.append(model(batch).detach().cpu().numpy())
        return np.concatenate(out).astype("float64").reshape(len(inputs), -1)

    return Trained("torch", model, scaler, history, count, predict_scaled)


def train_torch(model, x: np.ndarray, y: np.ndarray, spec: Mapping, epochs: int, device) -> dict:
    """spec MD7, TR1, TR2, FT6: Adam on the MSE over the H outputs, mini-batches in order.

    Learning-rate schedules, as run (config `lr_schedule`):
      constant  the learning rate throughout;
      step_lr   StepLR(step_size=lr_step_epochs, gamma=lr_gamma), stepped once per epoch (Transformer);
      onecycle  OneCycleLR(max_lr=learning_rate, pct_start), stepped once per batch (PatchTST, TimeMixer);
      halving   learning_rate x lr_decay_factor ** (epoch // max(1, epochs // lr_decay_divisor)),
                set at the start of each epoch (N-BEATS, AUNet).
    Gradient-norm clipping when the section has grad_clip_norm (Transformer, N-BEATS, AUNet).
    """
    import torch
    from torch import nn
    x_t = torch.from_numpy(np.ascontiguousarray(x)).to(device)
    y_t = torch.from_numpy(np.ascontiguousarray(y)).to(device)
    n, batch_size = len(x_t), int(spec["batch_size"])
    steps_per_epoch = math.ceil(n / batch_size)
    lr = float(spec["learning_rate"])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=float(spec.get("weight_decay", 0.0)))
    loss_fn = nn.MSELoss()
    schedule = spec["lr_schedule"]
    scheduler = None
    if schedule == "step_lr":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=spec["lr_step_epochs"],
                                                    gamma=spec["lr_gamma"])
    elif schedule == "onecycle":
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, epochs=epochs,
                                                        steps_per_epoch=steps_per_epoch,
                                                        pct_start=spec["pct_start"])
    elif schedule == "halving":
        decay_every = max(1, epochs // int(spec["lr_decay_divisor"]))
    elif schedule != "constant":
        raise ValueError(f"Unknown lr_schedule {schedule!r}.")
    clip = spec.get("grad_clip_norm")

    losses, rates = [], []
    for epoch in range(epochs):
        model.train()
        if schedule == "halving":
            for group in optimizer.param_groups:
                group["lr"] = lr * float(spec["lr_decay_factor"]) ** (epoch // decay_every)
        rates.append(optimizer.param_groups[0]["lr"])
        total = 0.0
        for start in range(0, n, batch_size):           # in order, never shuffled (MD7)
            xb, yb = x_t[start: start + batch_size], y_t[start: start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            optimizer.step()
            if schedule == "onecycle":
                scheduler.step()
            total += loss.item() * len(xb)
        if schedule == "step_lr":
            scheduler.step()
        losses.append(total / n)
    return {"loss": losses, "lr_at_epoch_start": rates}


def _check_training(cfg: Config) -> None:
    """The common settings this code implements (MD7, TR1); anything else is a spec change."""
    t = cfg.training
    if (t.loss, t.optimizer, t.scaling, t.shuffle) != ("mse", "adam", "minmax", False):
        raise ValueError("common/deep.py implements MSE, Adam, min-max scaling and unshuffled "
                         f"batches only (MD7); config has {t.to_dict()}.")


# --- final model files (MO1) -------------------------------------------------------------------

def save_final(cfg: Config, run: Run, trained: Trained, extra: Mapping | None = None) -> list[Path]:
    """spec MO1: the final model (trained on all development rows) with its scaler, in
    models/studyA/<model>/: model.keras or state_dict.pt, scaler.json and model_info.json."""
    from common.paths import model_dir
    from common.study_a import check_same_run
    check_same_run(run, trained.run_id)            # RP3: before any file is written
    folder = model_dir(cfg, "a", run.model)
    folder.mkdir(parents=True, exist_ok=True)
    if trained.framework == "keras":
        model_file = folder / "model.keras"
        trained.model.save(model_file)
    else:
        import torch
        model_file = folder / "state_dict.pt"
        torch.save(trained.model.state_dict(), model_file)
    scaler_file = folder / "scaler.json"
    trained.scaler.save(scaler_file)
    info_file = folder / "model_info.json"
    info = {"model": run.model, "run_id": run.run_id, "commit": run.git["commit"],
            "config_sha256": run.cfg.sha256,
            "fitted_on_rows": f"0-{cfg.study_a.development_rows - 1}",
            "lookback": cfg.study_a.lookback, "horizon": cfg.study_a.horizon,
            "param_count": trained.param_count, "epochs": len(trained.history["loss"]),
            "final_train_loss_scaled": trained.history["loss"][-1],
            "settings": cfg.models[run.model].to_dict(), **(dict(extra) if extra else {})}
    info_file.write_text(json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8")
    for path in (model_file, scaler_file, info_file):
        size = path.stat().st_size / 1e6
        note = "  (over 50 MB: keep it on Drive only, MO1)" if size > 50 else ""
        print(f"final model file: {path} ({size:.2f} MB){note}")
    return [model_file, scaler_file, info_file]
