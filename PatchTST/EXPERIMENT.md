# PatchTST Experiment: Biomass Heater Inlet Temperature Forecasting

This document describes the thesis experiment notebook `notebooks/final_patchtst.ipynb`. The rest of this folder (`layers/`, `models/`, `exp/`, `data_provider/`, `utils/`, `scripts/`, `run_longExp.py`, `Formers/`) is the vendored PatchTST reference implementation (Nie et al., ICLR 2023) and is kept only as a reference; the thesis experiment does not use its argparse CLI, its ETT/electricity/traffic/weather data loaders, or its `Exp_Main` trainer.

## Objective

Forecast the next value of:

- **Average T.F. Heater Serpentine Coil Inlet Temperature**

using PatchTST ("A Time Series is Worth 64 Words: Long-term Forecasting with Transformers", Nie et al., ICLR 2023), extending the same evaluation protocol used for the LSTM, GRU, Transformer, DLinear, and N-BEATS experiments in this repository so results are directly comparable.

## Model

PatchTST adds three ideas on top of a vanilla Transformer encoder:

1. **Patching** — the look-back window is split into overlapping sub-series patches (`patch_len`, `stride`); each patch becomes one attention token. Attention runs over `patch_num` tokens instead of `seq_len` time steps, so each token carries local semantic context and the attention sequence is much shorter.
2. **Channel independence** — each variate is embedded and encoded separately with shared weights. This series is univariate (`enc_in = 1`), so this reduces to a single channel, but the code path is kept faithful to the original.
3. **RevIN** — reversible instance normalization: each input window is normalized by its own mean/std before the encoder and de-normalized after the head, which makes the model robust to distribution shift between the training and test periods.

Data flow: `x [B, seq_len, C]` → RevIN norm → replication pad → `unfold` into patches → linear patch embedding + positional encoding → Transformer encoder → flatten head → `[B, pred_len, C]` → RevIN de-norm.

## Hyperparameters

**All hyperparameters live in one clearly-marked cell** in the notebook, so experiments can be re-run by editing that cell alone. Defaults follow the authors' univariate ETT script (`scripts/PatchTST/univariate/etth1.sh`), except `seq_len`/`pred_len`/`batch_size`/`epochs`, which are aligned with this thesis's protocol.

| Group | Parameters | Default |
|---|---|---|
| Windowing | `seq_len`, `pred_len`, `enc_in` | `96`, `1`, `1` |
| Patching | `patch_len`, `stride`, `padding_patch` | `16`, `8`, `'end'` (→ `patch_num = 12`) |
| Encoder | `e_layers`, `n_heads`, `d_model`, `d_ff` | `3`, `4`, `16`, `128` |
| Encoder (structural) | `norm`, `activation`, `res_attention`, `pre_norm`, `pe`, `learn_pe` | `'BatchNorm'`, `'gelu'`, `True`, `False`, `'zeros'`, `True` |
| Regularization | `dropout`, `fc_dropout`, `head_dropout`, `attn_dropout` | `0.3`, `0.3`, `0.0`, `0.0` |
| RevIN | `revin`, `affine`, `subtract_last` | `True`, `False`, `False` |
| Decomposition | `decomposition`, `kernel_size` | `False`, `25` |
| Head | `individual` | `False` |
| Optimization | `learning_rate`, `pct_start`, `batch_size`, `epochs` | `1e-4`, `0.3`, `64`, `200` |
| Early stopping | `use_early_stopping`, `patience` | `False`, `20` |
| Seed | `random_seed` | `2021` |

At the defaults the model has **16,833 trainable parameters** — by far the smallest of the recent neural models in this thesis (N-BEATS at paper defaults is ~26.6M), because `d_model = 16` and attention operates over only 12 patch tokens.

Two constraints are asserted in the hyperparameter cell so a bad combination fails immediately instead of erroring deep inside the model: `d_model % n_heads == 0`, and `patch_num >= 1`.

## Data Source

- CSV path: `drive/MyDrive/MSC Research Thesis/final_df_002.csv` (Colab), with local fallback paths commented in the notebook.
- Target column: `Average T.F. Heater Serpentine Coil Inlet Temperature`

## Methodology

### 1. Preprocessing

- Load CSV and keep the target temperature column.
- Fill missing values with `0`.
- Scale values to `[0, 1]` using `MinMaxScaler` (global), on top of which RevIN applies its own per-window normalization.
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
- Optimizer: Adam with a **OneCycleLR** schedule stepped once per mini-batch (`max_lr = learning_rate`, `pct_start` warm-up) — this is PatchTST's own `lradj='TST'` recipe from `exp/exp_main.py`
- Loss: MSE
- No shuffling of mini-batches (chronological order preserved)
- Optional early stopping on validation loss with best-weight restore (off by default so the fixed-epoch protocol stays comparable to the other notebooks)
- Metrics: MSE, RMSE, MAE on the original temperature scale

### 4. Evaluation

The notebook reports:

- Fold-wise train/validation metrics on original scale
- Mean and std CV metrics summary
- Final training on the full development set
- Final untouched holdout test metrics

## Visualization

IEEE-style figures (Times New Roman, 8pt, 300/600 dpi), matching the LSTM/GRU/Transformer/DLinear/N-BEATS notebooks:

- Fold-wise train vs validation MSE
- Final training convergence curve
- Holdout actual vs predicted series (normalized and original scales)
- Zoomed holdout views (first 500 and first 200 samples)
- **Per-fold learning curves** (train vs validation loss per epoch, log-scale) — an extra figure not in the earlier notebooks, added as an overfitting diagnostic

## Deviations from the vendored source

- The model classes are **re-implemented inline** in the notebook (rather than imported from `layers/`/`models/`) so the notebook is self-contained and runs in Colab without this package on `sys.path` — the same approach used in the DLinear and N-BEATS notebooks.
- The vendored `Coord2dPosEncoding` calls an undefined `pv(...)` helper, which makes `pe='lin2d'`/`'exp2d'` raise `NameError` in the original code. A small `pv` is defined in the notebook so every `pe` option is usable.
- `configs` is a plain `PatchTSTConfig` object built from the hyperparameter cell instead of an `argparse.Namespace`.

## How To Run

1. Open `notebooks/final_patchtst.ipynb` in Google Colab (recommended) or Jupyter.
2. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/` (Colab) or update `DATA_PATH_CANDIDATES` for a local run.
3. Adjust the **Hyperparameters** cell if desired.
4. Run cells top to bottom.
5. Collect CV and final holdout metrics from notebook outputs.

Runtime note: a reduced smoke run (3 epochs, 5-fold CV plus final fit) took ~61 s on CPU, so the configured 200 epochs extrapolates to roughly an hour on CPU and considerably less on a GPU runtime — far cheaper than the N-BEATS notebook at paper defaults.

## Reproducibility Notes

- `random_seed = 2021` (the authors' default) seeds torch/numpy/CUDA.
- The workflow is time-order preserving (no random data shuffling).
- The untouched test split is never used during inner cross-validation.
- Shared split protocol and metrics support direct comparison against the LSTM, GRU, Transformer, DLinear, and N-BEATS notebooks.
