# Models: Architecture, Parameters, and Code Location

All models share the protocol in [`overview.md`](overview.md). This file lists what's specific to each one. "Evaluation regime" tells you whether the untouched test set is fed real history at every step (**windowed**) or forecast in one long shot from the end of the development set (**recursive**) — this distinction is essential context, spelled out fully in [`caveats.md`](caveats.md).

## Statistical models — `statistical-models/notebooks/`

All four notebooks share one structure: load `final_df_002.csv` (or a local relative fallback), operate directly on the **raw, unscaled** target series (no MinMax scaling), use the shared expanding-window fold generator, and save outputs to a per-model Drive/local folder (`metrics_expanding_window.csv`, `summary_metrics.csv`, `untouched_test_predictions.csv`, IEEE PNGs).

**Evaluation regime: recursive.** Each model is fit once per fold on the fold's training block, then calls `.forecast(steps=len(validation_or_test))` to produce the *entire* multi-step-ahead forecast in one shot — no real intermediate values are fed back in.

| Notebook | Model | Order / config | Output folder |
|---|---|---|---|
| `ar_forecast.ipynb` | `AutoReg` (statsmodels) | `lags = 5` | `drive/MyDrive/AR` (Colab) |
| `moving_average_forecast.ipynb` | rolling-mean forecaster | `window_size = 4` | `drive/MyDrive/Moving_Average` |
| `arima_forecast.ipynb` | `ARIMA`-style via `SARIMAX` | `order = (1, 0, 5)` | `drive/MyDrive/ARIMA` |
| `sarima_forecast.ipynb` | `SARIMAX` | `order = (1, 0, 5)`, `seasonal_order = (1, 1, 1, 120)` | `data/SARIMA` (local, relative path — the one that has actually run and left artifacts in-repo, see `data/SARIMA/`) |

Common settings block printed at the top of each: `{'batch_size': 64, 'epochs': 200, 'train_size': 0.8, 'num_blocks': 6, ...}` — note `batch_size`/`epochs` are printed for consistency with the neural notebooks' header but are **not actually used** (statsmodels `.fit()` has no epoch/batch concept).

## Hybrid LSTM + ARIMA — `hybrid-models/notebooks/Hybrid_ExpandingWindow_Training.ipynb`

**Evaluation regime: recursive** (for validation/test — see below).

- Base learner: small LSTM on **raw, unscaled** values.
  - `n_lags = 10` (lookback window)
  - Architecture: `LSTM(50, return_sequences=False) → Dense(50, relu) → Dense(50, relu) → Dense(1)`
  - `batch_size = 64`, `epochs = 200`, Adam `lr = 0.001`, loss MSE
  - `SEED = 42` fixed for numpy/random/tensorflow
- Residual modeling: `pmdarima.auto_arima` picks an ARIMA order per fold on the LSTM's **training residuals** (`start_p/q=0, max_p/q=3, d=None, seasonal=False`); falls back to `ARIMA(1,0,0)` if too few residuals or `auto_arima` throws.
- Fold/final validation and test forecasts are produced by: (1) **recursively** self-feeding the LSTM step-by-step for the full horizon (`recursive_lstm_forecast`), plus (2) the ARIMA model's own `.forecast(steps=horizon)` on the residual series, summed together. No real intermediate values are used for either component during the forecast horizon.
- Picked ARIMA orders varied per fold: `(1,1,1)`, `(2,1,1)`, `(2,1,3)`, `(1,0,2)`, `(0,1,1)` (folds 1–5); final full-development order was `(0,1,1)`.
- **Known instability**: fold 5's validation MSE blew up to 3572.9 (vs. ~12–46 for the other folds) — a single catastrophic fold that dominates this model's CV validation mean/std. See [`caveats.md`](caveats.md) and [`results.md`](results.md).

## LSTM / GRU — `lstm-gru-models/notebooks/final_lstm.ipynb`, `final_gru.ipynb`

**Evaluation regime: windowed (teacher-forced).** Sliding windows with `lookback = 1` are built once over the **entire scaled series** (`create_ts_data`, 1-step lookback → next value), *then* split into dev/test/folds — so every test point sees the real previous value as input.

- Preprocessing: `MinMaxScaler(feature_range=(0,1))` on the target column only; `fillna(0)` before scaling.
- `batch_size = 64`, `epochs = 200`, `shuffle=False`, loss MSE, metrics `[mae, custom RMSE, mse]`.
- LSTM architecture: `LSTM(75, return_sequences=True) → LSTM(30, return_sequences=True) → LSTM(30) → Dense(1)`.
- GRU architecture: identical shape with `GRU` layers instead of `LSTM` (75/30/30 units).
- Optimizer: Keras default Adam (`compile(optimizer='adam')`, i.e. `lr=0.001`).
- Model/scaler save cells exist but are **commented out** in the current notebooks (paths would be `../../models/{lstm,gru}_2min.keras` etc.) — the `models/*.keras`/`*.npz`/`*.csv` files that DO exist in the repo are from an **earlier** run against a different target-column name; see [`caveats.md`](caveats.md).

## Transformer — `transformer-models/notebooks/train.ipynb` (actively-updated; `main.ipynb` is older/superseded)

**Evaluation regime: windowed (teacher-forced).** Sequences are rebuilt independently **within each fold** from that fold's raw block (`build_sequences_from_raw`), not pre-built once over the whole series — but each window still uses real historical values as input, so it's still one-step teacher-forced evaluation, just fold-local rather than global.

- Preprocessing: **log-returns then cumulative sum** (`np.diff(np.log(raw)).cumsum()`), scaled by `2.0` for training sequences only (`train_scale=2.0` for train, `1.0` for val/test) — inverse-transformed via `exp(cumsum + log(T0))` back to temperature for metrics, where `T0` is the first real value of that split.
- `input_window = 10`, `output_window = 1`, `batch_size = 64`, `epochs = 200`.
- Architecture: sine/cosine `PositionalEncoding` + `TransformerEncoder` (`feature_size=250`, `num_layers=2`, `nhead=10`, `dropout=0.0`) + `Linear(250, 1)` decoder. Causal (`_generate_square_subsequent_mask`) self-attention mask.
- Optimizer: Adam `lr=0.0005`, `StepLR(step_size=1, gamma=0.95)` stepped every epoch, gradient clipping `max_norm=0.7`.
- Model/meta save cells commented out; would save to `../../models/transformer_2min_state_dict.pth` + a `.npz` of architecture hyperparameters.
- ⚠️ The `transformer-models/README.md` says `epochs = 10 ("can be increased")` — this is **stale documentation**; the executed notebook cell output confirms `epochs = 200` was actually used for the results in `results.md`.

## DLinear — `DLinear/notebooks/final_dlinear.ipynb` (added in this agent session)

**Evaluation regime: windowed (teacher-forced),** fold-local sequence construction (same style as the Transformer notebook).

- The `DLinear/` folder's `README.md`, `models/`, `exp/`, `data_provider/`, `common/`-equivalent, `run_longExp.py`, `scripts/` are the **vendored cure-lab reference implementation** — kept for architecture reference only. The actual thesis experiment does **not** call into `exp_main.py`/its `gin`-less argparse CLI/its benchmark data loaders; the model classes are **re-implemented inline** in the notebook (simplified for a single univariate channel, `individual=False`).
- Preprocessing: `MinMaxScaler(0,1)` on the raw target, same as LSTM/GRU (not the Transformer's log-return scheme).
- Config (chosen interactively with the user — seq_len/pred_len were an open design choice DLinear needed that LSTM/GRU's trivial 1-step lookback didn't require):
  - `seq_len = 96` (look-back window — user chose the DLinear-paper default over matching the Transformer's `input_window=10`)
  - `pred_len = 1` (one-step-ahead, kept consistent with every other model)
  - `kernel_size = 25` (moving-average decomposition kernel)
  - `batch_size = 64`, `epochs = 200`, Adam `lr = 0.001` (no scheduler — simpler than the Transformer's, matching LSTM/GRU's plain-Adam style)
- Model: `MovingAvg` (`AvgPool1d` with front/end replicate-padding) → `SeriesDecomp` (residual = seasonal, moving-mean = trend) → one `Linear(seq_len, pred_len)` each for seasonal and trend branches, summed.
- Training loop is a **hand-rolled PyTorch loop** (no Keras `.fit()` equivalent exists for a raw `nn.Module`): sequential (non-shuffled) mini-batches, plain Adam+MSE, no gradient clipping (unlike the Transformer/N-BEATS notebooks).
- Documented separately in `DLinear/EXPERIMENT.md` (kept distinct from the vendored `README.md`).
- **Status: built and logic-validated (smoke-tested with `epochs=2` against the real dataset — correct shapes/training/metrics), but never executed at the configured full `epochs=200`.** No final numbers yet — see `results.md`'s pending section.

## N-BEATS — `NBeats/notebooks/final_nbeats.ipynb` (added in this agent session)

**Evaluation regime: windowed (teacher-forced),** fold-local sequence construction, same style as DLinear/Transformer.

- The `NBeats/` folder's `common/`, `models/`, `experiments/` (with `.gin` configs, `trainer.py`, M3/M4/Tourism/Electricity/Traffic data pipelines) are the **vendored ElementAI reference implementation** (CC BY-NC 4.0 licensed, Oreshkin et al. 2020) — reference only. The thesis notebook does **not** use its `gin`-configurable `trainer()`, its `TimeseriesSampler` (random-window meta-learning sampler), or its MAPE/MASE/SMAPE losses.
- Preprocessing: `MinMaxScaler(0,1)` on the raw target, same as DLinear/LSTM/GRU.
- Architecture choice: **generic basis**, at the original paper's **default (paper-default) size**, per explicit user choice among 3 offered options (small-generic / paper-default-generic / interpretable trend+seasonality):
  - `seq_len = 96`, `pred_len = 1` — carried over unchanged from the DLinear notebook, per user instruction to keep this consistent across the two most recent models.
  - `stacks = 30`, `layers = 4`, `layer_size = 512` — original N-BEATS/M4 paper defaults for the generic architecture. **~26.6M parameters** — far larger than every other model in this thesis (LSTM/GRU/Transformer/DLinear are all lightweight; this is not).
- Model: re-implemented inline (`NBeatsBlock`, `NBeats`, `GenericBasis`), dropping the multi-series padding mask (always all-ones here, since every window is fully populated — no ragged multi-series padding needed for a single fixed-length series).
- Training recipe deliberately keeps two idiosyncratic details from the vendored `trainer.py`, adapted from per-iteration to per-epoch (since this notebook trains fixed epochs over expanding-window folds, not N-BEATS's native random-window sampler):
  - Gradient-norm clipping at `1.0`
  - Step-wise LR decay: `lr = base_lr * 0.5 ** (epoch // (epochs // 3))`, `base_lr = 0.001`
  - Loss is plain **MSE**, not MAPE/MASE/SMAPE — kept consistent with every other model in this thesis (those losses are specific to the multi-series M3/M4-style benchmarks the vendored repo targets, not applicable/needed here).
- Documented in `NBeats/README.md` (no vendored README existed in this folder to conflict with, unlike DLinear).
- **Status: built and logic-validated (smoke-tested with `stacks=3, epochs=2` against the real dataset — correct shapes/training/metrics), but never executed at the configured full `stacks=30, epochs=200`.** Extrapolating from the smoke test's wall-clock time, the full paper-default config is roughly 1000× the smoke test's compute — likely **several hours on CPU**; a GPU Colab runtime is strongly recommended. No final numbers yet.
