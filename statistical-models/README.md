# AI Development for Biomass Heaters

## Overview
This repository contains statistical time-series forecasting workflows for biomass heater temperature prediction, aligned with the Transformer training protocol used in the sibling project Transformer-Model-TS-Forecasting.

The development includes four methods:
- Auto-Regressive (AR)
- ARIMA
- Moving Average
- SARIMA

Both Python scripts and Jupyter notebooks are included. The notebooks in the notebooks folder are built to mirror the Transformer notebook evaluation style.

## Target Variable
Average T.F. Heater Serpentine Coil Inlet Temperature

## Data Source
The notebooks are configured to load the dataset from Google Drive (same style as the Transformer training notebook):
- drive/MyDrive/MSC Research Thesis/final_df_002.csv

Local CSV files are also available under the dataset folder for script-based execution.

## Implemented Evaluation Protocol
The notebooks use strict chronological evaluation:
1. Outer split: first 80 percent for development, last 20 percent as untouched test.
2. Inner split on development: 6 equal chronological blocks.
3. Expanding-window folds: 5 folds where training grows over time and validation is always the next block.

This avoids random shuffling and preserves time order.

## Shared Experiment Parameters
The following experiment configuration is intentionally aligned across notebooks:
- input_window = 10
- output_window = 1
- batch_size = 64
- epochs = 200
- TRAIN_SIZE = 0.8
- NUM_BLOCKS = 6

Method-specific parameters:
- AR: lag_order = 5
- ARIMA: order = (1, 0, 5)
- Moving Average: window_size = 4
- SARIMA: order = (1, 0, 5), seasonal_order = (1, 1, 1, 120)

## Metrics and Reporting
Each notebook computes:
- MSE
- RMSE
- MAE

Reported outputs include:
- Fold-wise train and validation metrics
- Final development-train metrics
- Untouched test metrics
- Summary table of key splits

## IEEE-Style Visualization
Each notebook generates publication-oriented plots with IEEE-like formatting:
- Fold-wise Train vs Validation MSE
- Untouched Test Actual vs Predicted

Formatting choices include serif fonts, compact figure sizes, high DPI export, and grid styling suitable for manuscript figures.

## Notebook Files
- notebooks/ar_forecast.ipynb
- notebooks/arima_forecast.ipynb
- notebooks/moving_average_forecast.ipynb
- notebooks/sarima_forecast.ipynb

## Script Files
- ar_forecast.py
- arima_forecast.py
- moving_average_forecast.py
- sarima_forecast.py

## Output Artifacts
Results are saved into method folders:
- AR
- ARIMA
- Moving average
- SARIMA

Typical generated files:
- metrics_expanding_window.csv
- summary_metrics.csv
- untouched_test_predictions.csv
- ieee_fold_mse.png
- ieee_test_actual_vs_pred.png

Legacy outputs from script runs may also exist in these folders, such as metrics.txt, predictions.csv, and additional forecast plots.

## Environment Setup
Install dependencies:

pip install -r requirements.txt

Core packages include:
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn
- scipy
- statsmodels
- tqdm
- ipykernel

## How to Run
Option 1: Run notebooks (recommended for this development)
1. Open a notebook from the notebooks folder.
2. If using Colab, mount Google Drive in the first setup cell.
3. Confirm DATA_PATH points to your dataset file.
4. Run cells top-to-bottom.

Option 2: Run scripts
Use the corresponding Python script for each method from the repository root.

## Notes
- The chronological split strategy is designed for realistic forecasting evaluation.
- Expanding-window validation provides a stronger estimate of temporal generalization than random splits.
- Keep dataset schema consistent, especially Date Time and target column naming.
