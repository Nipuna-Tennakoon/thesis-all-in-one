# Chronos Experiment: Biomass Heater Inlet Temperature Forecasting (Zero-Shot)

This document describes `notebooks/final_chronos.ipynb`. Unlike every other model folder in this repository, there is **no vendored source tree here** — Chronos is consumed as an installed package (`chronos-forecasting`) with weights pulled from the HuggingFace Hub.

## Objective

Forecast the next value of:

- **Average T.F. Heater Serpentine Coil Inlet Temperature**

using **Chronos** (Ansari et al., *Chronos: Learning the Language of Time Series*, TMLR 2024) **with no training whatsoever**. Pretrained weights are downloaded and frozen. This measures how well a general-purpose pretrained forecaster transfers zero-shot to this biomass-heater series, against the seven models trained specifically on it.

## Model

Chronos treats forecasting as a language-modelling problem:

1. Each context window is scaled by its own mean absolute value, then **quantized into a fixed vocabulary of bins**, turning real numbers into discrete tokens.
2. A T5-style encoder-decoder (`chronos-t5-*`) or a direct-multistep variant (`chronos-bolt-*`) predicts the next token(s), trained on a large corpus of real and synthetic series.
3. Inference yields a **predictive distribution**, summarised as quantiles — so Chronos is probabilistic, unlike every trained model in this thesis.

At the default `amazon/chronos-bolt-small` the checkpoint has **47,718,016 parameters, all frozen**.

## Configuration

All settings live in one clearly-marked cell. Defaults:

| Group | Parameter | Default |
|---|---|---|
| Checkpoint | `model_id` | `amazon/chronos-bolt-small` |
| Windowing | `context_length`, `pred_len` | `96`, `1` |
| Point forecast | `point_forecast` | `'median'` |
| Uncertainty | `quantile_levels` | `[0.1, 0.5, 0.9]` |
| Inference | `inference_batch_size`, `torch_dtype` | `256`, `float32` |
| Seed | `random_seed` | `2021` |

`context_length = 96` matches the DLinear / PatchTST / TimeMixer notebooks so the comparison is like-for-like.

### Available checkpoints

| Family | IDs | Params |
|---|---|---|
| Chronos-Bolt | `amazon/chronos-bolt-tiny`, `-mini`, `-small`, `-base` | 9M – 205M |
| Chronos (T5) | `amazon/chronos-t5-tiny`, `-mini`, `-small`, `-base`, `-large` | 8M – 710M |

`BaseChronosPipeline.from_pretrained` dispatches to the correct implementation from the checkpoint config, so one call handles every ID.

### ⚠️ `point_forecast` is a no-op on the Bolt models

For `chronos-bolt-*`, `predict_quantiles()` returns the median **as** the mean — the library source says so explicitly (`# NOTE: the median is returned as the mean here`, `chronos_bolt.py`). So `'median'` and `'mean'` produce byte-identical numbers on Bolt; that is expected, not a bug. The toggle only matters on the sample-based `chronos-t5-*` checkpoints, where the mean is a genuine sample mean. Since MSE is minimised by the conditional mean and MAE by the median, running both is worthwhile on a T5 checkpoint.

## Data Source

- CSV path: `drive/MyDrive/MSC Research Thesis/final_df_002.csv` (Colab), local fallback commented in the notebook.
- Target column: `Average T.F. Heater Serpentine Coil Inlet Temperature`

### No `MinMaxScaler` on the inputs

Every *trained* notebook scales the target to `[0, 1]` before fitting. Chronos performs its own internal instance normalization per context window and expects natural-scale values, so this notebook feeds **raw temperatures** and receives raw temperatures back.

This costs nothing in comparability — all metrics in this thesis are reported on the original temperature scale regardless. A `MinMaxScaler` is still fitted, but **only** to render the normalized panel of the holdout figure so the figure set matches the other notebooks.

## Methodology

### 1. Evaluation protocol — adapted for a model that never trains

Nothing is fitted, so the trained notebooks' train/validation distinction **does not exist**: the series never updated a single parameter, which makes *every* block held-out data. Reporting a "train MSE" would be meaningless. The notebook therefore reports **inference (test) metrics per chronological block**:

| Summary row | Meaning |
|---|---|
| `Fold-wise inference (5 blocks)` | inference on development blocks 2–6, mean ± std |
| `Untouched test (single)` | inference on the untouched 20% test block — the headline number |

The development set is cut into the same 6 chronological blocks the trained notebooks use (earliest rows trimmed for even division). Those notebooks validate on blocks 2–6, so **blocks 2–6 are the five segments evaluated here** — exactly the segments behind their `CV validation (5-fold)` row, making the two rows directly comparable. Block 1 is excluded solely because it is never a validation block in the trained protocol.

The `Untouched test (single)` label is kept byte-identical so `summary.ipynb` can still parse the CSV. A warning banner is printed above the table so nobody mistakes the fold-wise row for a training fit.

There is no expanding *training* prefix anywhere: a model that never trains has no use for one.

### 2. One-step-ahead rolling inference

For each target index `j` the model receives **only** `series[j - 96 : j]` and predicts `series[j]`. Windows never overlap the predicted value, and are built independently inside each block so none crosses a block boundary. This is the same **windowed** regime as LSTM/GRU/Transformer/DLinear/N-BEATS/PatchTST/TimeMixer.

### 3. Metrics

MSE, RMSE, MAE on the original temperature scale, plus R² and the empirical coverage of the q0.1–q0.9 interval.

## Visualization

IEEE-style figures (Times New Roman, 8pt, 300/600 dpi):

- Zero-shot inference MSE per development block, with the untouched-test MSE as a reference line
- Holdout actual vs predicted (normalized and original scales)
- Zoomed holdout views (first 500 and first 200 samples)
- **Forecast interval plot** — the q0.1–q0.9 band with empirical coverage. No trained model in this thesis can produce this, since they all emit a single point forecast; worth including in the write-up.

## Results (executed)

Verified end-to-end on the real dataset; the whole notebook runs in **~35 s on CPU**.

| Row | MSE | RMSE | MAE |
|---|---|---|---|
| Fold-wise inference (5 blocks) | 3.2525 ± 0.5477 | 1.7984 ± 0.1511 | 1.1749 ± 0.1159 |
| **Untouched test (single)** | **2.6805** | **1.6372** | **1.0387** |

Per-block MSE: 4.0075 / 2.7543 / 3.2853 / 2.6962 / 3.5194 (blocks 2–6). Test R² = 0.7820.

Uncertainty calibration: nominal 80% interval (q0.1–q0.9) achieved **84.5% empirical coverage** with a mean width of 3.652 °C — slightly conservative, i.e. well calibrated and not over-confident on this series.

**Interpretation.** Zero-shot Chronos lands at test MSE 2.6805 against 2.33–2.59 for the seven models trained on this dataset — within roughly 4% of the *worst* trained model (PatchTST, 2.5899) and about 15% behind the best (LSTM, 2.3283), **having never seen this series**. Given that the trained models are themselves statistically indistinguishable from one another (see `docs/results.md`), this is a strong result and a reportable finding: on a smooth, slow-moving univariate signal near its noise floor, a pretrained foundation model is competitive with bespoke training at zero training cost.

## How To Run

1. Open `notebooks/final_chronos.ipynb` in Colab (recommended) or Jupyter.
2. Run the install cell — `chronos-forecasting` only adds `accelerate` and `einops` on top of this thesis's existing environment, so it is safe locally too (no version conflicts with torch / transformers / numpy / scipy).
3. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/` or update `DATA_PATH_CANDIDATES`.
4. Adjust the **Configuration** cell if desired.
5. Run cells top to bottom.

## Reproducibility Notes

- `random_seed = 2021` seeds torch/numpy. Note `chronos-bolt-*` is deterministic given a context (it emits quantiles directly rather than sampling), so results are exactly reproducible; `chronos-t5-*` draws samples and will vary slightly between runs.
- No weights are saved — the pretrained checkpoint lives in the HuggingFace cache.
- The untouched test split is evaluated exactly once, at the end.
- Nothing about this series was used for training, so leakage is only possible if the plant's data appeared in Chronos's pretraining corpus. That corpus is public (real + synthetic open datasets) and this is proprietary 2024 industrial data, so contamination is very unlikely — but it cannot be proven absent, and is worth one sentence of acknowledgement in the write-up.
