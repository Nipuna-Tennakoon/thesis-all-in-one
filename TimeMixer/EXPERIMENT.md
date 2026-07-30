# TimeMixer Experiment: Biomass Heater Inlet Temperature Forecasting

This document describes the thesis experiment notebook `notebooks/final_timemixer.ipynb`. The rest of this folder (`layers/`, `models/`, `exp/`, `data_provider/`, `utils/`, `scripts/`, `run.py`) is the vendored TimeMixer reference implementation (Wang et al., ICLR 2024) and is kept only as a reference; the thesis experiment does not use its argparse CLI, its ETT/ECL/Solar/Traffic/Weather/M4/PEMS data loaders, or its `Exp_Long_Term_Forecast` trainer.

## Objective

Forecast the next value of:

- **Average T.F. Heater Serpentine Coil Inlet Temperature**

using TimeMixer ("TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting", Wang et al., ICLR 2024), extending the same evaluation protocol used for the LSTM, GRU, Transformer, DLinear, N-BEATS, and PatchTST experiments in this repository so results are directly comparable.

## Model

TimeMixer is an all-MLP architecture (no attention) built on the premise that a series looks different at different sampling rates: fine scales carry fluctuations, coarse scales carry macro trend. Two stages:

1. **Past-Decomposable-Mixing (PDM)** — the input window is average-pooled into several scales (96 → 48 → 24 → 12 at the defaults below). Each scale is split into *seasonal* and *trend* components, then seasonal components are mixed **bottom-up** (fine → coarse, since fine scales hold seasonal detail) while trend components are mixed **top-down** (coarse → fine, since coarse scales hold reliable trend). This directional asymmetry is TimeMixer's central claim.
2. **Future-Multipredictor-Mixing (FMM)** — one linear predictor per scale forecasts the horizon, and their outputs are **summed** into an ensemble, so each resolution contributes a vote.

Non-stationary normalization (`Normalize`, a RevIN variant with learnable affine terms) wraps the whole model.

### Univariate suitability — verified before implementation

TimeMixer handles univariate input natively via `channel_independence = 1`: each channel is reshaped to `(B*N, T, 1)` and processed separately, so with `enc_in = 1` **every mechanism above stays fully active** — the multi-scale mixing operates over *time*, not across variates. No exogenous variables and no calendar/time features are required (`x_mark` is passed as `None` throughout).

Checked directly against the vendored code:

- Forward pass runs, output is finite, shape `[B, pred_len, 1]`.
- Training works: overfits a single batch cleanly (loss 2.23 → 0.029 over 80 steps), gradients finite.
- **No extra dependencies.** `models/TimeMixer.py` imports only `layers/Autoformer_EncDec.py`, `layers/Embed.py` and `layers/StandardNorm.py`, all pure-torch. The `einops` / `reformer_pytorch` / `pytorch_wavelets` packages in `requirements.txt` are needed only by *other* models in that repo (Reformer, Mamba, the DWT decomposition), not by TimeMixer.
- Five parameters legitimately receive **no gradient**: `pdm_blocks.*.layer_norm.{weight,bias}` are declared in `PastDecomposableMixing.__init__` but never used in its `forward`, and `enc_embedding.temporal_embedding.embed.weight` is unused because `x_mark=None`. This is dead code in the authors' implementation; harmless, and preserved so the module structure matches upstream.

### Constraints found (all asserted in the notebook)

| Constraint | Failure mode if violated |
|---|---|
| `down_sampling_layers >= 1` | `MultiScaleSeasonMixing.forward` indexes `season_list[1]` → `IndexError` |
| `down_sampling_method ∈ {'avg','max','conv'}` | `_multi_scale_process_inputs` returns a bare tensor instead of a list of scales → confusing `not enough values to unpack` |
| `seq_len // down_sampling_window ** down_sampling_layers >= 1` | zero-length coarsest scale → degenerate `Linear` layers |
| `c_out == enc_in` | reshape mismatch in `future_multi_mixing` |

⚠️ **The vendored `run.py` defaults to `down_sampling_layers=0` and `down_sampling_window=1`, which crash TimeMixer.** Every author script overrides them. The notebook asserts against this so the failure is immediate and legible rather than a deep `IndexError`.

## Hyperparameters

**All hyperparameters live in one clearly-marked cell** in the notebook, so experiments can be re-run by editing that cell alone. Defaults follow the authors' `scripts/long_term_forecast/ETT_script/TimeMixer_ETTh1_unify.sh`, except `seq_len`/`pred_len`/`batch_size`/`epochs`, which are aligned with this thesis's protocol.

| Group | Parameters | Default |
|---|---|---|
| Windowing | `seq_len`, `pred_len`, `label_len`, `enc_in`, `c_out` | `96`, `1`, `0`, `1`, `1` |
| Multi-scale | `down_sampling_layers`, `down_sampling_window`, `down_sampling_method` | `3`, `2`, `'avg'` (→ scales `[96, 48, 24, 12]`) |
| Mixing | `e_layers`, `d_model`, `d_ff`, `dropout` | `2`, `16`, `32`, `0.1` |
| Decomposition | `decomp_method`, `moving_avg`, `top_k` | `'moving_avg'`, `25`, `5` |
| Channels | `channel_independence` | `1` (univariate-correct) |
| Normalization | `use_norm`, `use_future_temporal_feature` | `1`, `0` |
| Optimization | `learning_rate`, `pct_start`, `batch_size`, `epochs` | `0.01`, `0.2`, `64`, `200` |
| Early stopping | `use_early_stopping`, `patience` | `False`, `20` |
| Seed | `random_seed` | `2021` |

At the defaults the model has **57,969 trainable parameters** — small, in line with PatchTST (~16.8k) and the retuned N-BEATS, and far below N-BEATS at paper defaults (~26.6M). Consistent with the lesson recorded in `docs/caveats.md` §4a, this is appropriate for a 5760-row dataset.

⚠️ **Note on `learning_rate = 0.01`**: this is the authors' ETTh1 value, tuned for `train_epochs = 10`. This notebook runs `epochs = 200` for protocol consistency. OneCycleLR still anneals to ~0 by the end so it is self-limiting, and the smoke run showed no instability — but a lower `max_lr` (e.g. `1e-3`) is worth trying if training looks unstable, and `use_early_stopping = True` is available.

## Data Source

- CSV path: `drive/MyDrive/MSC Research Thesis/final_df_002.csv` (Colab), with local fallback paths commented in the notebook.
- Target column: `Average T.F. Heater Serpentine Coil Inlet Temperature`

## Methodology

### 1. Preprocessing

- Load CSV and keep the target temperature column.
- Fill missing values with `0`.
- Scale values to `[0, 1]` using `MinMaxScaler` (global), on top of which `Normalize` applies its own per-window non-stationary normalization inside the model.
- Build sliding windows of length `seq_len` mapping to `pred_len` future steps, shaped `[n, seq_len, 1]` → `[n, pred_len, 1]`.

### 2. Chronological Split Strategy

- Outer split: first `80%` development, last `20%` untouched test.
- Inner split on development set: `6` equal chronological blocks.
- Expanding-window CV: `5` folds.
	- Fold 1: block 1 train, block 2 validate
	- Fold 2: blocks 1-2 train, block 3 validate
	- ...
	- Fold 5: blocks 1-5 train, block 6 validate
- Sliding windows are built independently within each fold's train/validation block, so no window crosses a fold boundary.

### 3. Training Configuration

- `batch_size = 64`, `epochs = 200` (matching every other notebook in this thesis)
- Optimizer: Adam with a **OneCycleLR** schedule stepped once per mini-batch (`max_lr = learning_rate`, `pct_start` warm-up) — the authors' own `lradj='TST'` recipe from `exp/exp_long_term_forecasting.py`
- Loss: MSE
- No shuffling of mini-batches (chronological order preserved)
- Optional early stopping on validation loss with best-weight restore (off by default so the fixed-epoch protocol stays comparable)
- Metrics: MSE, RMSE, MAE on the original temperature scale

### 4. Evaluation

The notebook reports:

- Fold-wise train/validation metrics on original scale
- Mean and std CV metrics summary
- Final training on the full development set
- Final untouched holdout test metrics

## Visualization

IEEE-style figures (Times New Roman, 8pt, 300/600 dpi), matching the other notebooks:

- Fold-wise train vs validation MSE
- Final training convergence curve
- Holdout actual vs predicted series (normalized and original scales)
- Zoomed holdout views (first 500 and first 200 samples)
- **Per-fold learning curves** (train vs validation loss per epoch, log-scale) — overfitting diagnostic, as in the PatchTST notebook

## Deviations from the vendored source

- The model is **re-implemented inline** in the notebook (rather than imported from `models/`/`layers/`) so the notebook is self-contained and runs in Colab without this package on `sys.path` — the same approach as the DLinear, N-BEATS and PatchTST notebooks.
- **Only the forecasting path is kept.** The vendored `Model` also carries `imputation`, `anomaly_detection` and `classification` branches that this thesis does not use. Everything on the forecasting path is preserved verbatim, including the unused `layer_norm` noted above.
- `configs` is a plain `TimeMixerConfig` object built from the hyperparameter cell instead of an `argparse.Namespace`.
- `_multi_scale_process_inputs` moves the `conv` downsampling layer to the input's device (the vendored version constructs it on CPU inside `forward`, which would break on GPU when `down_sampling_method='conv'`).

## How To Run

1. Open `notebooks/final_timemixer.ipynb` in Google Colab (recommended) or Jupyter.
2. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/` (Colab) or update `DATA_PATH_CANDIDATES` for a local run.
3. Adjust the **Hyperparameters** cell if desired.
4. Run cells top to bottom.
5. Collect CV and final holdout metrics from notebook outputs.

Runtime note: a reduced smoke run (3 epochs, 5-fold CV + final fit + all figures) took ~93 s on CPU, so the configured 200 epochs extrapolates to roughly 1.5–2 hours on CPU and considerably less on a GPU runtime.

## Reproducibility Notes

- `random_seed = 2021` seeds torch/numpy/CUDA.
- The workflow is time-order preserving (no random data shuffling).
- The untouched test split is never used during inner cross-validation.
- Shared split protocol and metrics support direct comparison against the LSTM, GRU, Transformer, DLinear, N-BEATS, and PatchTST notebooks.
