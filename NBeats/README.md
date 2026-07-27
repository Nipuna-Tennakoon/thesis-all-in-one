# N-BEATS Experiment: Biomass Heater Inlet Temperature Forecasting

This document describes the thesis experiment notebook `notebooks/final_nbeats.ipynb`. The rest of this folder (`common/`, `models/`, `experiments/`) is the vendored N-BEATS reference implementation from Element AI (Oreshkin et al., 2020) and is kept only as a reference for the model definition; the thesis experiment itself does not use its `gin`-configured trainer, M3/M4/Tourism/Electricity/Traffic data pipelines, or MAPE/MASE/SMAPE losses.

## Objective

Forecast the next value of:

- **Average T.F. Heater Serpentine Coil Inlet Temperature**

using N-BEATS ("N-BEATS: Neural basis expansion analysis for interpretable time series forecasting", Oreshkin et al., 2020), extending the same evaluation protocol used for the LSTM, GRU, Transformer, and DLinear experiments in this repository so results are directly comparable.

## Model

N-BEATS stacks fully-connected blocks; each block consumes the residual of the input window and produces a backcast (subtracted from the residual passed to the next block) and a forecast (accumulated across blocks). This notebook uses the **generic** basis (unconstrained backcast/forecast projection) at the original paper's default size:

- `seq_len = 96` (look-back/backcast window, carried over unchanged from the DLinear notebook)
- `pred_len = 1` (one-step-ahead, matching every other model in this thesis)
- `stacks = 30`, `layers = 4`, `layer_size = 512` (N-BEATS/M4 paper defaults, generic architecture) — roughly 26.6M parameters, far larger than any other model in this thesis. A GPU runtime is strongly recommended; 200 epochs across 5 CV folds plus a final fit is slow on CPU.

## Data Source

- CSV path: `drive/MyDrive/MSC Research Thesis/final_df_002.csv` (Colab), with local fallback paths commented in the notebook.
- Target column: `Average T.F. Heater Serpentine Coil Inlet Temperature`

## Methodology

### 1. Preprocessing

- Load CSV and keep the target temperature column.
- Fill missing values with `0`.
- Scale values to `[0, 1]` using `MinMaxScaler`.
- Build sliding windows of length `seq_len` mapping to `pred_len` future steps.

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

- `batch_size = 64`
- `epochs = 200`
- Optimizer: Adam, `lr = 0.001`, with N-BEATS's own step-wise decay (lr halves every `epochs // 3` epochs, adapted from the source repo's per-iteration decay to this notebook's per-epoch training loop)
- Gradient-norm clipping at `1.0` (matches `NBeats/experiments/trainer.py`)
- Loss: MSE (not MAPE/MASE/SMAPE — kept consistent with every other model in this thesis, since those losses are specific to the multi-series M3/M4-style benchmarks the original repo targets)
- No shuffling of mini-batches (chronological order preserved)
- Metrics: MSE, RMSE, MAE

### 4. Evaluation

The notebook reports:

- Fold-wise train/validation metrics on original scale
- Mean and std CV metrics summary
- Final training on the full development set
- Final untouched holdout test metrics

## Visualization

IEEE-style figures (Times New Roman, 8pt, 300/600 dpi), matching the LSTM/GRU/Transformer/DLinear notebooks:

- Fold-wise train vs validation MSE
- Final training convergence curve
- Holdout actual vs predicted series (normalized and original scales)
- Zoomed holdout views (first 500 and first 200 samples)

## How To Run

1. Open `notebooks/final_nbeats.ipynb` in Google Colab (recommended — GPU runtime) or Jupyter.
2. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/` (Colab) or update `DATA_PATH_CANDIDATES` for a local run.
3. Run cells top to bottom.
4. Collect CV and final holdout metrics from notebook outputs.

## Reproducibility Notes

- The workflow is time-order preserving (no random data shuffling).
- The untouched test split is never used during inner cross-validation.
- Shared split protocol and metrics support direct comparison against the LSTM, GRU, Transformer, and DLinear notebooks.
