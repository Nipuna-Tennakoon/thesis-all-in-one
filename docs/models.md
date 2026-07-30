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
  - `epochs = 200`, Adam `lr = 0.001` (no scheduler — simpler than the Transformer's, matching LSTM/GRU's plain-Adam style)
- Model: `MovingAvg` (`AvgPool1d` with front/end replicate-padding) → `SeriesDecomp` (residual = seasonal, moving-mean = trend) → one `Linear(seq_len, pred_len)` each for seasonal and trend branches, summed.
- Training loop is a **hand-rolled PyTorch loop** (no Keras `.fit()` equivalent exists for a raw `nn.Module`): sequential (non-shuffled) mini-batches, plain Adam+MSE, no gradient clipping (unlike the Transformer/N-BEATS notebooks).
- Documented separately in `DLinear/EXPERIMENT.md` (kept distinct from the vendored `README.md`).
- **Status: EXECUTED.** As-run config per the notebook's own output: `seq_len=96, pred_len=1, kernel_size=25, epochs=200`, **`batch_size=32`** (the author lowered this from the 64 the notebook shipped with). Results are in [`results.md`](results.md).

## N-BEATS — `NBeats/notebooks/final_nbeats.ipynb` (added in this agent session)

**Evaluation regime: windowed (teacher-forced),** fold-local sequence construction, same style as DLinear/Transformer.

- The `NBeats/` folder's `common/`, `models/`, `experiments/` (with `.gin` configs, `trainer.py`, M3/M4/Tourism/Electricity/Traffic data pipelines) are the **vendored ElementAI reference implementation** (CC BY-NC 4.0 licensed, Oreshkin et al. 2020) — reference only. The thesis notebook does **not** use its `gin`-configurable `trainer()`, its `TimeseriesSampler` (random-window meta-learning sampler), or its MAPE/MASE/SMAPE losses.
- Preprocessing: `MinMaxScaler(0,1)` on the raw target, same as DLinear/LSTM/GRU.
- Architecture choice: **generic basis**. The notebook originally shipped at the paper-default size (per explicit user choice among small-generic / paper-default-generic / interpretable trend+seasonality), but that configuration **overfit badly** and was then tuned down — see the as-run config under *Status* below.
  - As-shipped (superseded): `seq_len = 96`, `stacks = 30`, `layers = 4`, `layer_size = 512` — original N-BEATS/M4 generic defaults, **~26.6M parameters**.
- Model: re-implemented inline (`NBeatsBlock`, `NBeats`, `GenericBasis`), dropping the multi-series padding mask (always all-ones here, since every window is fully populated — no ragged multi-series padding needed for a single fixed-length series).
- **Dropout was added to `NBeatsBlock` after the fact** (applied after each ReLU in the FC stack, before the `basis_parameters` projection) because the vendored implementation has *no* regularization at all and the first full run overfit. The `dropout` arg is threaded through `build_nbeats_model()` from the hyperparameter block.
- Training recipe deliberately keeps two idiosyncratic details from the vendored `trainer.py`, adapted from per-iteration to per-epoch (since this notebook trains fixed epochs over expanding-window folds, not N-BEATS's native random-window sampler):
  - Gradient-norm clipping at `1.0`
  - Step-wise LR decay: `lr = base_lr * 0.5 ** (epoch // (epochs // 3))`, `base_lr = 0.001`
  - Loss is plain **MSE**, not MAPE/MASE/SMAPE — kept consistent with every other model in this thesis (those losses are specific to the multi-series M3/M4-style benchmarks the vendored repo targets, not applicable/needed here).
- Documented in `NBeats/README.md` (no vendored README existed in this folder to conflict with, unlike DLinear).
- **Status: EXECUTED, after an overfitting-driven retune.** As-run config per the notebook's own output: **`seq_len=10`** (dropped from 96), **`stacks=2, layers=1, layer_size=128`** (down from 30/4/512), **`dropout=0.25`**, `pred_len=1`, `batch_size=64`, `epochs=200`, `lr=1e-4`. The retune worked — the train/validation gap closed (see [`results.md`](results.md)); the paper-default configuration had produced train MSE ≈ 0.26 against test MSE ≈ 3.10.
  - **Lesson worth keeping:** on this dataset (5760 rows, univariate, one-step-ahead) the paper-default capacities from the long-horizon multivariate benchmark literature are far too large. Small models regularized with dropout beat them. Expect the same for any further architectures added from that literature.

## PatchTST — `PatchTST/notebooks/final_patchtst.ipynb` (added in a later agent session)

**Evaluation regime: windowed (teacher-forced),** fold-local sequence construction, same style as DLinear/N-BEATS/Transformer.

- The `PatchTST/` folder's `layers/`, `models/`, `exp/`, `data_provider/`, `utils/`, `scripts/`, `run_longExp.py` and the whole `Formers/` subtree (FEDformer, Pyraformer, Autoformer/Informer/Transformer shell scripts) are the **vendored PatchTST reference implementation** (Nie et al., ICLR 2023) — reference only. The thesis notebook does **not** use its argparse CLI, its ETT/electricity/traffic/weather data loaders, or its `Exp_Main` trainer.
- Preprocessing: `MinMaxScaler(0,1)` on the raw target (same as DLinear/N-BEATS/LSTM/GRU), on top of which **RevIN** applies its own per-window normalization inside the model.
- Model: re-implemented inline (RevIN, patching, `TSTiEncoder`, `TSTEncoder`, `TSTEncoderLayer`, `_MultiheadAttention`, `_ScaledDotProductAttention`, `Flatten_Head`, `PatchTST_backbone`, `PatchTST`) so the notebook is self-contained and Colab-portable without the vendored package on `sys.path`.
- Three architectural ideas, all faithful to the paper:
  1. **Patching** — the look-back window is `unfold`ed into overlapping patches (`patch_len`, `stride`); each patch is one attention token. `patch_num = (seq_len - patch_len)/stride + 1`, `+1` when `padding_patch='end'` (a `ReplicationPad1d`).
  2. **Channel independence** — variates encoded separately with shared weights; degenerate here since `enc_in = 1`, but the code path is intact.
  3. **RevIN** — reversible instance normalization; each window normalized by its own mean/std pre-encoder, de-normalized post-head. This is the main reason PatchTST is comparatively robust to the train/test distribution shift in this series.
- **All hyperparameters are collected in one dedicated cell** (per explicit user request) so experiments only require editing that cell. Defaults follow the authors' univariate ETT script (`scripts/PatchTST/univariate/etth1.sh`): `seq_len=96, pred_len=1, enc_in=1, patch_len=16, stride=8, padding_patch='end'` (→ `patch_num=12`), `e_layers=3, n_heads=4, d_model=16, d_ff=128`, `dropout=0.3, fc_dropout=0.3, head_dropout=0.0, attn_dropout=0.0`, `revin=True, affine=False, subtract_last=False`, `decomposition=False, kernel_size=25`, `individual=False`, `learning_rate=1e-4, pct_start=0.3, batch_size=64, epochs=200`, `random_seed=2021`. Also exposed: `norm` (BatchNorm/LayerNorm), `activation` (gelu/relu), `res_attention`, `pre_norm`, `pe`, `learn_pe`.
  - **~16,833 trainable parameters at defaults** — the smallest of the recent neural models by a wide margin (`d_model=16`, attention over only 12 tokens). Consistent with the N-BEATS lesson above, this is a feature, not an oversight.
- Training follows PatchTST's own `lradj='TST'` recipe from `exp/exp_main.py`: Adam + **OneCycleLR stepped once per mini-batch** (`max_lr=learning_rate`, `pct_start` warm-up). Loss MSE. Mini-batches sequential/non-shuffled.
- **Optional early stopping** on validation loss with best-weight restore (`use_early_stopping`, `patience`), defaulting to **off** so the fixed-epoch protocol stays comparable to the other notebooks. Included because of the N-BEATS overfitting experience.
- Two deliberate deviations from the vendored source, both noted in the notebook:
  - The vendored `Coord2dPosEncoding` calls an **undefined `pv(...)`** helper — `pe='lin2d'`/`'exp2d'` would raise `NameError` in the original code. A small `pv` is defined so every `pe` option works.
  - `configs` is a plain `PatchTSTConfig` object built from the hyperparameter cell instead of an `argparse.Namespace`.
- Adds one figure the earlier notebooks don't have: **per-fold learning curves** (train vs. validation loss per epoch, log-scale) as an overfitting diagnostic.
- Documented in `PatchTST/EXPERIMENT.md` (kept distinct from the vendored subtree, which has no top-level README of its own).
- **Status: EXECUTED, unmodified at the shipped defaults.** No retune was needed — train (2.8548) and test (2.5899) are consistent, confirming the deliberately small default (~16.8k params, chosen in light of the N-BEATS overfitting lesson) was right for this dataset. Results in [`results.md`](results.md). Note PatchTST came out **worst of the windowed family on test MSE** despite having the *best* CV train MSE — the CV-to-test ranking inverts, which is itself evidence that the family is not really separated.

## TimeMixer — `TimeMixer/notebooks/final_timemixer.ipynb` (added in a later agent session)

**Evaluation regime: windowed (teacher-forced),** fold-local sequence construction, same style as DLinear/PatchTST.

- The `TimeMixer/` folder's `layers/`, `models/`, `exp/`, `data_provider/`, `utils/`, `scripts/`, `run.py` are the **vendored TimeMixer reference implementation** (Wang et al., ICLR 2024) — reference only. The thesis notebook does **not** use its argparse CLI, its ETT/ECL/Solar/Traffic/Weather/M4/PEMS data loaders, or its `Exp_Long_Term_Forecast` trainer.
- Preprocessing: `MinMaxScaler(0,1)` on the raw target (same as DLinear/PatchTST/N-BEATS/LSTM/GRU), on top of which `Normalize` (a RevIN variant with learnable affine) applies per-window non-stationary normalization inside the model.
- Architecture — an **all-MLP** design, no attention anywhere. Two stages:
  1. **Past-Decomposable-Mixing (PDM)**: the window is average-pooled into several scales (`[96, 48, 24, 12]` at defaults). Each scale is split into seasonal/trend, then seasonal components mix **bottom-up** (fine→coarse) while trend components mix **top-down** (coarse→fine). This directional asymmetry is the paper's central claim.
  2. **Future-Multipredictor-Mixing (FMM)**: one linear predictor per scale, outputs **summed** into an ensemble.
- **Univariate is native and was verified before implementation** — this is the key difference from TimeXer (which was investigated and rejected, see below). With `channel_independence=1`, each channel is reshaped to `(B*N, T, 1)` and processed separately, so at `enc_in=1` *every* mechanism stays fully active: the multi-scale mixing operates over **time**, not across variates. Confirmed empirically: forward pass finite, trains properly (overfits a single batch 2.23 → 0.029 over 80 steps), no exogenous variables or calendar features needed (`x_mark=None` throughout).
- **No extra dependencies**: `models/TimeMixer.py` imports only 3 pure-torch layer files. The `einops`/`reformer_pytorch`/`pytorch_wavelets` entries in `requirements.txt` are for *other* models in that repo (Reformer, Mamba, DWT), not TimeMixer.
- Model is re-implemented inline, **forecasting path only** — the vendored `Model` also carries `imputation`/`anomaly_detection`/`classification` branches this thesis doesn't use. The forecasting path is preserved verbatim, including dead code (see below).
- **All hyperparameters in one dedicated cell**, as in the PatchTST notebook. Defaults follow the authors' `TimeMixer_ETTh1_unify.sh`: `seq_len=96, pred_len=1, down_sampling_layers=3, down_sampling_window=2, down_sampling_method='avg'` (→ scales `[96,48,24,12]`), `e_layers=2, d_model=16, d_ff=32, dropout=0.1`, `decomp_method='moving_avg', moving_avg=25`, `channel_independence=1`, `use_norm=1`, `epochs=200, batch_size=64`, Adam+OneCycleLR `max_lr=0.01, pct_start=0.2`. **57,969 params** — small, in line with PatchTST and the retuned N-BEATS.
- Training follows the authors' `lradj='TST'` recipe: Adam + OneCycleLR stepped per mini-batch. Optional early stopping with best-weight restore (default off, protocol consistency).
- ⚠️ `learning_rate=0.01` is the authors' ETTh1 value tuned for `train_epochs=10`, while this notebook runs 200. OneCycleLR anneals to ~0 so it's self-limiting and the smoke run was stable, but `1e-3` is the fallback if instability appears.

### Constraints and latent bugs found in the vendored TimeMixer

All four are asserted in the notebook's hyperparameter cell so violations fail immediately with a legible message (verified: each guard fires):

| Constraint | Failure mode if violated |
|---|---|
| `down_sampling_layers >= 1` | `MultiScaleSeasonMixing.forward` indexes `season_list[1]` → `IndexError` |
| `down_sampling_method ∈ {avg,max,conv}` | `_multi_scale_process_inputs` returns a bare tensor instead of a list of scales → confusing `not enough values to unpack` |
| coarsest scale `seq_len // window**layers >= 1` | zero-length coarsest scale → degenerate `Linear` layers |
| `c_out == enc_in` | reshape mismatch in `future_multi_mixing` |

- ⚠️ **The vendored `run.py` defaults (`down_sampling_layers=0`, `down_sampling_window=1`) crash TimeMixer.** Every author script overrides them. Same category of latent bug as PatchTST's undefined `pv`.
- The notebook also fixes a device bug: the vendored `__multi_scale_process_inputs` constructs the `conv` downsampling layer inside `forward` without moving it to the input's device, which would break on GPU when `down_sampling_method='conv'`. The notebook adds `.to(x_enc.device)`.
- Five parameters legitimately receive **no gradient** — `pdm_blocks.*.layer_norm.{weight,bias}` (declared in `PastDecomposableMixing.__init__`, never used in its `forward`) and `enc_embedding.temporal_embedding.embed.weight` (unused because `x_mark=None`). Dead code upstream; preserved so the module structure matches.
- Documented in `TimeMixer/EXPERIMENT.md`.
- **Status: built and validated, not yet executed at full scale.** A 3-epoch run of the complete pipeline finished in ~93 s on CPU (→ ~1.5–2 h for `epochs=200`), already reaching test MSE 2.67 with no train/test gap. See [`results.md`](results.md).

## TimeXer — investigated and REJECTED (no notebook)

`TimeXer/` was added and then removed. Recorded here so the decision isn't re-litigated:

TimeXer's contribution is cross-attention between an **endogenous** target and **exogenous** covariates. Verified against its code:

- `features='MS'` or `'S'` with `enc_in=1` **crashes**: `ex_embed` is built from `x_enc[:, :, :-1]`, which is empty for a single channel → `RuntimeError: cannot reshape tensor of 0 elements`. It only runs if calendar/time features are supplied, in which case the cross-attention attends purely to *time-feature* tokens, not exogenous series.
- Only `features='M'` with `enc_in=1` runs cleanly, and there the cross-attention attends to a single variate token derived from the target itself — the mechanism is **inert**.

So in a strictly univariate setting TimeXer is not merely unhelpful, it is **partly inapplicable by construction**, and what remains duplicates PatchTST (patch the window, self-attend over patches) with a dead cross-attention branch. The author's thesis is univariate-only, so it was excluded. This is the technical justification to give if asked.

**If scope ever widens**, the exogenous option is available: `final_df_002.csv` has 7 non-target sensor columns (`Heater Heat Output`, `T.F Heater Outlet Flow Transmitter`, `T.F. Heater Serpentine Coil Outlet Temperature`, `Heater Outlet Flue Gas O2 Analyzer`, `T.F. Heater Outlet Flue Gas Temperature`, `Average T.F. Heater Outlet Temperature`, `Average Furnace Exit Temperature`). Given that six univariate architectures are clustered at what looks like the task's noise floor, adding exogenous drivers is the one avenue likely to actually improve accuracy rather than reshuffle it — worth a future-work sentence even if never run.
