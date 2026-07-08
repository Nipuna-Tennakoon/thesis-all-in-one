# LSTM and GRU Architectures for Time Series Forecasting

This repository contains two notebook-based deep learning experiments for one-step-ahead forecasting of heater inlet temperature:

- `final_lstm.ipynb`
- `final_gru.ipynb`

Both notebooks are aligned to the same evaluation protocol so results are directly comparable.

## Objective

Forecast the next value of:

- **Average T.F. Heater Serpentine Coil Inlet Temperature**

using recurrent neural network architectures (LSTM and GRU) under a strict chronological setup suitable for time-series validation.

## Project Structure

- `final_lstm.ipynb`: Full LSTM training, expanding-window validation, final holdout evaluation, and IEEE-style plots.
- `final_gru.ipynb`: Full GRU training, expanding-window validation, final holdout evaluation, and IEEE-style plots.
- `README.md`: Project documentation.

## Data Source

The notebooks are configured for Google Colab + Google Drive.

- Drive mount: `drive.mount('/content/drive')`
- CSV path: `drive/MyDrive/MSC Research Thesis/final_df_002.csv`

Expected target column:

- `Average T.F. Heater Serpentine Coil Inlet Temperature`

## Methodology

### 1. Preprocessing

- Load CSV and keep the target temperature column.
- Fill missing values with `0`.
- Scale values to `[0, 1]` using `MinMaxScaler`.
- Convert to supervised format using a 1-step lookback.

### 2. Chronological Split Strategy

- Outer split: first `80%` development, last `20%` untouched test.
- Inner split on development set: `6` equal chronological blocks.
- Expanding-window CV: `5` folds.
	- Fold 1: block 1 train, block 2 validate
	- Fold 2: blocks 1-2 train, block 3 validate
	- ...
	- Fold 5: blocks 1-5 train, block 6 validate

Note: the development set length must be divisible by 6 for this exact fold scheme.

### 3. Training Configuration

Shared key settings:

- `batch_size = 64`
- `epochs = 200`
- `shuffle = False`
- Loss: MSE
- Metrics: MSE, RMSE (custom), MAE

Architecture details:

- LSTM: stacked LSTM layers + Dense(1)
- GRU: stacked GRU layers + Dense(1)

### 4. Evaluation

Each notebook reports:

- Fold-wise train/validation metrics on original scale
- Mean CV metrics summary
- Final training on full development set
- Final untouched holdout test metrics

Metrics used:

- MSE
- RMSE
- MAE

## Visualization

The notebooks generate IEEE-style figures, including:

- Fold-wise train vs validation MSE
- Final training convergence curve
- Holdout actual vs predicted series (normalized and original scales)
- Zoomed holdout views for qualitative inspection

## Requirements

Typical Python dependencies used in the notebooks:

- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `tensorflow` / `keras`

If running in Colab, install missing packages with:

```python
!pip install numpy pandas matplotlib scikit-learn tensorflow
```

## How To Run

### Google Colab (recommended)

1. Upload or open each notebook in Colab.
2. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/`.
3. Run cells top to bottom.
4. Collect CV and final holdout metrics from notebook outputs.

### Local Jupyter

If running locally, update the dataset path and remove/skip Drive mount cells.

## Reproducibility Notes

- The workflow is time-order preserving (no random data shuffling).
- The untouched test split is never used during inner cross-validation.
- Direct comparison between LSTM and GRU is supported by shared split protocol and metrics.

## License

This repository is for research and academic experimentation.
