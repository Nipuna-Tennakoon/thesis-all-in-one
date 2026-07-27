# DLinear Experiment: Biomass Heater Inlet Temperature Forecasting

This document describes the thesis experiment notebook `notebooks/final_dlinear.ipynb`, which is separate from the vendored DLinear codebase described in `README.md`.

## Objective

Forecast the next value of:

- **Average T.F. Heater Serpentine Coil Inlet Temperature**

using DLinear ("Are Transformers Effective for Time Series Forecasting?", Zeng et al., 2022), extending the same evaluation protocol used for the LSTM, GRU, and Transformer experiments in this repository so results are directly comparable.

## Model

DLinear decomposes each look-back window into a trend component (extracted via moving average) and a seasonal/residual component, and maps each to the forecast horizon with a single linear layer per branch. The univariate (single-channel) variant is used here.

- `seq_len = 96` (look-back window, DLinear paper default)
- `pred_len = 1` (one-step-ahead, matching every other model in this thesis)
- `kernel_size = 25` (moving-average decomposition kernel)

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
- Optimizer: Adam, `lr = 0.001`
- Loss: MSE
- No shuffling of mini-batches (chronological order preserved)
- Metrics: MSE, RMSE, MAE

### 4. Evaluation

The notebook reports:

- Fold-wise train/validation metrics on original scale
- Mean and std CV metrics summary
- Final training on the full development set
- Final untouched holdout test metrics

## Visualization

IEEE-style figures (Times New Roman, 8pt, 300/600 dpi), matching the LSTM/GRU/Transformer notebooks:

- Fold-wise train vs validation MSE
- Final training convergence curve
- Holdout actual vs predicted series (normalized and original scales)
- Zoomed holdout views (first 500 and first 200 samples)

## How To Run

1. Open `notebooks/final_dlinear.ipynb` in Google Colab (recommended) or Jupyter.
2. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/` (Colab) or update `DATA_PATH_CANDIDATES` for a local run.
3. Run cells top to bottom.
4. Collect CV and final holdout metrics from notebook outputs.

## Reproducibility Notes

- The workflow is time-order preserving (no random data shuffling).
- The untouched test split is never used during inner cross-validation.
- Shared split protocol and metrics support direct comparison against the LSTM, GRU, and Transformer notebooks.
