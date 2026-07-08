# Time Series Forecasting for Biomass Heater IoT Data

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.8%2B-orange)](https://pytorch.org/)

## Overview

This repository trains a Transformer model for one-step-ahead forecasting of:

- Average T.F. Heater Serpentine Coil Inlet Temperature

The current training workflow is implemented in `src/train.ipynb` and uses:

- A chronological outer holdout test split (untouched until the end)
- Expanding-window cross-validation inside the development set
- Metrics reported on the original temperature scale (MSE, RMSE, MAE)

## Current Workflow (Notebook-Aligned)

### 1. Data and target

- Data file: `drive/MyDrive/MSC Research Thesis/final_df_002.csv` (inside Colab)
- Target series: `Average T.F. Heater Serpentine Coil Inlet Temperature`

### 2. Outer split (final untouched test)

- Data is sorted chronologically
- First 80% -> development set
- Last 20% -> untouched final test set (evaluated once at the end)

For a 5,760-row dataset this is:

- Development: 4,608 rows
- Untouched test: 1,152 rows

### 3. Inner validation (expanding-window CV on development set)

- Development set is divided into 6 equal chronological blocks
- Block size is `len(development_set) / 6` (768 rows when development has 4,608 rows)
- 5 folds are evaluated:

1. Train block 1, validate block 2
2. Train blocks 1-2, validate block 3
3. Train blocks 1-3, validate block 4
4. Train blocks 1-4, validate block 5
5. Train blocks 1-5, validate block 6

Training window grows each fold while validation window size stays fixed.

### 4. Final training and final test

- Model is reinitialized
- Trained on full development set (80%)
- Evaluated on untouched test set (20%) once

## Preprocessing and Sequence Construction

The notebook uses:

1. Log returns: `np.diff(np.log(raw_values))`
2. Cumulative sum of log returns
3. Sliding windows: `input_window = 10`, `output_window = 1`

Note: training sequences are scaled by 2.0 (as in notebook), and converted back to original scale for reporting.

## Model and Training Configuration

Current configuration in `src/train.ipynb`:

- Model: Transformer encoder with positional encoding
- `feature_size = 250`
- `num_layers = 2`
- `nhead = 10`
- `dropout = 0.0`
- Loss: `MSELoss`
- Optimizer: `Adam`
- Learning rate: `0.0005`
- Scheduler: `StepLR(gamma=0.95)`
- Batch size: `64`
- Epochs: `10` (can be increased)
- Gradient clipping: `max_norm = 0.7`

## Metrics Reported

The notebook reports metrics on original temperature scale:

- MSE
- RMSE
- MAE

Reported groups:

- Per-fold train and validation metrics (5 expanding-window folds)
- Cross-validation means (train mean, validation mean)
- Final development-train metrics
- Final untouched-test metrics

## How to Run

### Option A: Google Colab (current notebook path)

1. Open `src/train.ipynb`
2. Mount Google Drive in the first cell
3. Ensure CSV path is valid:
   - `drive/MyDrive/MSC Research Thesis/final_df_002.csv`
4. Run all cells top-to-bottom

### Option B: Local Jupyter

Update the CSV path in the data loading cell to a local path, then run:

```bash
jupyter notebook src/train.ipynb
```

## Repository Structure

```text
.
├── data/
│   ├── boeing.csv
│   ├── facebook.csv
│   ├── final_df_002.csv
│   ├── jp_morgan.csv
│   └── sampling/
├── model/
│   └── transformer_model.pth
├── src/
│   ├── main.ipynb
│   ├── main.py
│   └── train.ipynb
├── requirements.txt
└── README.md
```

## Notes

- `src/train.ipynb` is the actively updated experiment notebook.
- If you change data length, expanding-window fold block size is computed automatically.


