# Project Overview

## Research idea

Univariate time series forecasting of an industrial biomass heater's serpentine coil inlet temperature, one step ahead, comparing classical statistical models, a hybrid statistical/neural model, and increasingly modern neural forecasters (RNNs → Transformer → linear/decomposition-based → basis-expansion → patch-based Transformer → all-MLP multiscale mixing). The comparison is designed as a fair, protocol-matched benchmark: every model is evaluated under the same chronological split and the same metrics, so later notebooks were built by explicitly mirroring the earlier ones rather than designing independently.

## Dataset

- Source sensor readings live in `data/final_df_001.csv` (14 columns, sensor-level, includes **duplicate** redundant sensor pairs, e.g. two separate "Serpentine Coil Inlet Temperature No.1/No.2" readings and two furnace exit temperature readings, three outlet temperature readings).
- `data/final_df_002.csv` is the **engineered/cleaned** dataset (9 columns) where redundant sensor pairs have been averaged into single `Average ...` columns. **This is the file every forecasting notebook actually trains on.**
- Both files have 5760 rows at a **10-minute** sampling cadence, spanning `2024-08-01 06:40:00` → `2024-09-10 06:30:00` (~40 days). Verified from the `Date Time` column (median delta = `0 days 00:10:00`).
- Target column (current/canonical): **`Average T.F. Heater Serpentine Coil Inlet Temperature`**.
  - ⚠️ An older pipeline iteration used the column name `T.F. Heater Serpentine Coil Inlet Temperature` (no "Average" prefix) — see [`caveats.md`](caveats.md) for where this still shows up.
- `data/sampling/sampled_{2,4,6,8,10}min.csv` — a **different, earlier** resampling of the signal: `sampled_2min.csv` starts at `2024-06-22 00:00:00` (a different date range from `final_df_002.csv`) and uses the old no-"Average" column name. Only used by the root-level "second experiment" cross-interval generalization notebook (see [`results.md`](results.md)); **not** used by any of the per-model training notebooks, which all standardize on the 10-minute `final_df_002.csv`.
  - ⚠️ Because of this, the `2min` token in filenames under `models/` (and in the commented-out save paths inside the DLinear/N-BEATS/PatchTST notebooks; TimeMixer's uses `_10min` instead) is **misleading** — see [`caveats.md`](caveats.md).

## Repository map

```
data/                       raw + engineered CSVs, resampled variants, SARIMA output folder
eda/                        exploratory notebooks (cleaning, processing, feature selection,
                             decomposition survey, IEEE-style visualization reference)
statistical-models/         AR, MA, ARIMA, SARIMA notebooks + README
lstm-gru-models/            final_lstm.ipynb, final_gru.ipynb + README
transformer-models/         main.ipynb (older), train.ipynb (actively-updated) + README
hybrid-models/              Hybrid_ExpandingWindow_Training.ipynb (LSTM + ARIMA-on-residuals) + README
DLinear/                    vendored cure-lab DLinear repo (reference only) + notebooks/final_dlinear.ipynb
                            + EXPERIMENT.md (thesis-specific doc, separate from the vendored README.md)
NBeats/                     vendored ElementAI N-BEATS repo (reference only) + notebooks/final_nbeats.ipynb
                            + README.md (thesis-specific doc — no vendored README existed to conflict with)
PatchTST/                   vendored PatchTST repo incl. Formers/ (reference only)
                            + notebooks/final_patchtst.ipynb + EXPERIMENT.md (thesis-specific doc)
TimeMixer/                  vendored TimeMixer repo (reference only)
                            + notebooks/final_timemixer.ipynb + EXPERIMENT.md (thesis-specific doc)
models/                     saved model artifacts + metrics CSVs — MIXED VINTAGE, see caveats.md
results/                    exported IEEE figures per model (DLinear.png, NBeats.png, LSTM.png, ...)
summary.ipynb               (root) cross-model test-metric comparison tool, reads per-model summary CSVs
statistical_test.ipynb      (root) significance testing across models' CV-fold validation MSE
second_experiment_interval_eval.ipynb  (root) zero-shot generalization of saved models to 4/6/8/10-min data
docs/                       <- you are here. Persistent knowledge base for agents working in this repo.
                            (was named agent_mem/ before being renamed to docs/)
```

## Shared experimental protocol (used by every model, statistical and neural alike)

1. **Outer split** — chronological: first 80% of rows = development set, last 20% = untouched test set. The untouched test set is evaluated exactly once, at the very end, never during cross-validation.
2. **Inner split** — the development set is divided into 6 equal contiguous chronological blocks, producing **5 expanding-window CV folds**:
   - Fold 1: train on block 1, validate on block 2
   - Fold 2: train on blocks 1–2, validate on block 3
   - …
   - Fold 5: train on blocks 1–5, validate on block 6
   - If development length isn't evenly divisible by 6, the **earliest** rows are trimmed (every notebook prints how many rows were trimmed).
   - For the 5760-row / 80% split: development = 4608 rows, untouched test = 1152 rows, block size = 768 rows.
3. **Metrics** — MSE, RMSE, MAE, always reported on the **original temperature scale** (°C / °C²), even for models that internally work on MinMax-scaled values, log-returns, or cumulative sums — every notebook inverse-transforms before computing metrics.
4. **No shuffling** — chronological order is preserved everywhere (`shuffle=False` in Keras calls; sequential, non-shuffled mini-batches in the hand-rolled PyTorch loops).
5. **IEEE-style plotting** — the exact same `rcParams` dict is pasted into every plotting cell across every notebook:
   ```python
   {
       "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
       "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
       "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
       "lines.linewidth": 0.4-0.9 (varies slightly by notebook),
       "figure.dpi": 300, "savefig.dpi": 600,
   }
   ```
   Figure sizes: `(3.5, 2.4)` for single-column IEEE figures, `(6.8, 2.6)` for double/normalized+original side-by-side panels.
6. **Standard training budget for gradient-based models** — `epochs = 200` and `batch_size = 64` are the shared baseline (LSTM, GRU, Transformer, Hybrid's LSTM leg, N-BEATS, PatchTST, TimeMixer). One exception: the executed DLinear run used `batch_size = 32`. See [`models.md`](models.md) for each model's actual as-run configuration and where its own recipe (optimizer, LR schedule, loss) departs from a plain Adam+MSE default.
7. **Reporting structure** — every notebook ends with the same 4-row summary table: `CV train (5-fold)`, `CV validation (5-fold)`, `Final development train (single)`, `Untouched test (single)`, each with mean ± std where applicable.

Read [`caveats.md`](caveats.md) before assuming any two models' numbers are apples-to-apples — the split/metric protocol is shared, but **how the untouched test set is fed to the model at inference time differs by model family**, which matters a lot.
