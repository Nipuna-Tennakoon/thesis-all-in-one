# LSTM-ARIMA Hybrid Forecasting (Notebook Workflow)

This repository contains a notebook-first implementation of a hybrid time-series forecasting pipeline:
- LSTM models the main nonlinear dynamics.
- ARIMA models LSTM residuals for error correction.
- Final forecast combines both signals.

The current project workflow is fully notebook-based.

## Objective

Forecast the target series:
- Average T.F. Heater Serpentine Coil Inlet Temperature

with a two-stage hybrid model:
1. LSTM base prediction.
2. ARIMA residual correction.

## Repository Structure

- [notebooks/Hybrid_ExpandingWindow_Training.ipynb](notebooks/Hybrid_ExpandingWindow_Training.ipynb): Main training, validation, final retraining, test evaluation, and plotting workflow.
- [Explaination.md](Explaination.md): Conceptual notes on LSTM, ARIMA, and hybrid modeling.
- [requirements.txt](requirements.txt): Python dependencies.
- [results/output.txt](results/output.txt): Existing run output summary artifact.
- [results/model_losses_log.txt](results/model_losses_log.txt): Existing metric log artifact.

## Method Summary

### Data setup
- Dataset is loaded from Google Drive in the notebook.
- Target column is selected and converted to a numeric array.
- Missing values are removed before modeling.

### Chronological split and expanding-window validation
- Outer split: 80% development, 20% untouched test.
- Inner split: development set is divided into 6 chronological blocks.
- Expanding-window folds: 5 folds total, where each fold trains on all past blocks and validates on the next block.

### Hybrid model logic
1. Train LSTM on lagged supervised windows.
2. Compute training residuals: actual - LSTM prediction.
3. Fit ARIMA on residuals.
4. Hybrid forecast = LSTM recursive forecast + ARIMA residual forecast.

### Metrics
- MSE
- RMSE
- MAE

Metrics are reported per fold and in final summary splits:
- CV train mean
- CV validation mean
- Final development train
- Untouched test

## Notebook Parameters

The main notebook currently uses:
- n_lags = 10
- batch_size = 64
- epochs = 200
- learning_rate = 0.001
- number_nodes = 50
- outer_train_ratio = 0.8
- num_blocks = 6

## How To Run

1. Open [notebooks/Hybrid_ExpandingWindow_Training.ipynb](notebooks/Hybrid_ExpandingWindow_Training.ipynb) in Jupyter or Google Colab.
2. Mount Google Drive from the notebook cell.
3. Confirm DATA_PATH points to your dataset in Drive:
	- drive/MyDrive/MSC Research Thesis/final_df_002.csv
4. Run cells top-to-bottom.

The notebook includes an install cell for pmdarima:
- !pip install pmdarima

## IEEE-Style Plotting

The notebook generates IEEE-style plots with:
- serif font family (Times New Roman fallback stack)
- compact single-column style figure sizes
- high DPI settings for publication-ready output

Charts included:
- Fold-wise train vs validation MSE
- Final training convergence curve
- Untouched test actual vs hybrid predicted

## Environment Setup

Install project dependencies locally if needed:

pip install -r requirements.txt

Common notebook dependencies used:
- numpy
- pandas
- matplotlib
- tensorflow
- scikit-learn
- statsmodels
- pmdarima

## Notes

- Keep data in chronological order; do not shuffle.
- Recursive forecasting may accumulate error with horizon length.
- ARIMA correction is used to reduce systematic residual patterns from LSTM.

## Troubleshooting

- If dataset load fails, check Drive mount status and DATA_PATH.
- If pmdarima installation fails in Colab, rerun the install cell and restart runtime if required.
- If training is slow, reduce epochs for experimentation and restore for final runs.

## License

No explicit license file is present yet. Add one before public distribution.
