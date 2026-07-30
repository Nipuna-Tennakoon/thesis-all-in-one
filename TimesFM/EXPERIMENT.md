# TimesFM Experiment: Biomass Heater Inlet Temperature Forecasting (Zero-Shot)

This document describes `notebooks/final_timesfm.ipynb`. Like the Chronos folder, there is no vendored
source tree — TimesFM is consumed through `transformers` as `TimesFmModelForPrediction`, with weights
pulled from the HuggingFace Hub.

## Objective

Forecast the next value of **Average T.F. Heater Serpentine Coil Inlet Temperature** using **TimesFM**
(Das et al., *A decoder-only foundation model for time-series forecasting*, ICML 2024) **with no
training**. Pretrained weights are downloaded and frozen — a zero-shot transfer experiment, structured
exactly like the Chronos notebook so the numbers drop into the same comparison table.

## Model

TimesFM is a **decoder-only** patched Transformer:

1. The context is cut into non-overlapping **patches of 32 steps**, each embedded as one token.
2. A causal decoder stack attends over the patch tokens.
3. The output head emits a whole output patch at once, so long horizons need few decode steps. The 2.0
   checkpoint returns `horizon_length = 128` steps per call; this notebook scores only the first, since
   the thesis forecasts one step ahead.
4. Each step carries a **mean plus 9 quantiles** (0.1 … 0.9), so TimesFM is probabilistic — like
   Chronos and Moirai, unlike every trained model in this thesis.

A per-series `freq` indicator (0 = high, 1 = medium, 2 = low) hints at how fast the series moves. Our
data is 10-minute, so `FREQ_ID = 0`.

`google/timesfm-2.0-500m-pytorch` is ~500M parameters (about 2 GB to download, then cached).

## Output contract (verified against the transformers source)

`TimesFmModelForPrediction.forward(past_values=..., freq=..., return_dict=True)` accepts
`past_values` as a **list of 1-D tensors** (one per series, variable length — it slices the last
`context_length` and pads internally) and returns:

| Field | Shape | Meaning |
|---|---|---|
| `mean_predictions` | `[batch, horizon_length]` | the mean forecast |
| `full_predictions` | `[batch, horizon_length, 1 + n_quantiles]` | **column 0 is the mean**, columns 1.. are `config.quantiles` in order |

Confirmed in `transformers/models/timesfm/modeling_timesfm.py`: `mean_outputs = full_outputs[:, :, 0]`,
and the quantile loss uses `full_outputs[:, :, 1:]`. The notebook therefore maps a requested quantile
`q` to column `1 + config.quantiles.index(q)`, reading the list off the loaded checkpoint rather than
hard-coding it, and raises if a requested quantile is not one the checkpoint produces.

## Configuration

All settings live in one cell. Defaults:

| Parameter | Default |
|---|---|
| `MODEL_ID` | `google/timesfm-2.0-500m-pytorch` |
| `CTX` | `96` |
| `PDT` | `1` |
| `FREQ_ID` | `0` (high frequency) |
| `POINT` | `'mean'` |
| `QUANTILES` | `[0.1, 0.5, 0.9]` |
| `BSZ` | `256` on GPU, `32` on CPU |
| `ATTN` | `'sdpa'` |
| `SEED` | `2021` |

### On `CTX = 96`

96 is the look-back every other notebook uses (DLinear / PatchTST / TimeMixer / Chronos / Moirai), which
is what makes the comparison fair. It is also exactly **3 × 32**, so it aligns with TimesFM's patch
length and avoids internal padding.

The checkpoint's *native* context is 512. Passing a shorter context is supported, but note this means
TimesFM is being evaluated well below the scale it was designed for. Raising `CTX` is a one-line change
and worth trying to see the model at its intended scale — but that number would no longer be directly
comparable to the trained models.

### On `POINT`

`'mean'` (column 0) is the default because MSE — the thesis headline metric — is minimised by the
conditional mean. `'median'` (column `1 + index(0.5)` = 5) is available and minimises MAE. Unlike
Chronos-Bolt, where the two are literally the same tensor, here they are genuinely different values.

## Installation

TimesFM is exposed by `transformers` only in recent releases; it is **absent from transformers 4.49**.
The install cell checks `hasattr(transformers, 'TimesFmModelForPrediction')` and upgrades if needed.

`transformers` is pure Python, so upgrading it does not touch `torch`, `numpy` or any compiled
extension — this is a materially safer install than the `uni2ts` one in the Moirai notebook, with no
ABI risk. The one failure mode is upgrading *after* `transformers` was already imported in the session,
where the new files on disk are not the ones in memory; the cell detects that and tells you to restart.

## Methodology

### Evaluation protocol — identical to the Chronos notebook

Nothing is fitted, so there is no train/validation distinction: the series never updated a parameter,
which makes *every* block held-out. Reporting a "train MSE" would be meaningless. The notebook reports
**inference (test) metrics per chronological block**:

| Summary row | Meaning |
|---|---|
| `Fold-wise inference (5 blocks)` | inference on development blocks 2–6, mean ± std |
| `Untouched test (single)` | inference on the untouched 20% test block — the headline number |

The development set is cut into the same 6 chronological blocks the trained notebooks use; those
validate on blocks 2–6, so blocks 2–6 are the five segments evaluated here — exactly the segments
behind their `CV validation (5-fold)` row. The `Untouched test (single)` label is byte-identical so
`summary.ipynb` can parse the CSV.

### Rolling one-step-ahead inference

For target index `j` the model receives **only** `series[j - 96 : j]` and predicts `series[j]`. Windows
never overlap the predicted value and are built independently inside each block, so none crosses a block
boundary. This is the same **windowed** regime as the trained models, so the comparison is like-for-like.

With `CTX = 96` and `PDT = 1` the untouched test block yields **1056 windows — the same count as the
Chronos notebook**, so the zero-shot models are evaluated on identical windows.

### Preprocessing

Raw temperatures are fed to the model: TimesFM normalizes each context window internally and expects
natural-scale values, so there is no `MinMaxScaler` on the inputs. All metrics are on the original
temperature scale regardless. A scaler is fitted only to draw the normalized panel of the holdout figure.

## Visualization

IEEE-style figures (Times New Roman, 8pt, 300/600 dpi), matching the other notebooks:

- Zero-shot inference MSE per development block, with the untouched-test MSE as a reference line
- Holdout actual vs predicted (normalized and original scales)
- Zoomed holdout views (first 500 and first 200 samples)
- **Forecast-interval plot** with empirical coverage of the q0.1–q0.9 band

## Verification status

**The notebook code is verified; the real weights are not.**

Executed end-to-end against the real dataset with a stubbed model reproducing TimesFM's exact output
contract (`mean_predictions [B, 128]`, `full_predictions [B, 128, 10]` with the mean in column 0).
Covered window construction, batching, the quantile-column mapping, block-wise metrics, the summary
table and every figure. Run twice, with `POINT='mean'` and `POINT='median'`, to exercise both
point-forecast paths. Both clean.

The transformers API was verified by reading `modeling_timesfm.py` and `configuration_timesfm.py`
directly — the `forward` signature, the `full_predictions` layout, and `patch_length=32`,
`context_length=512`, `horizon_length=128`, `quantiles=(0.1…0.9)`.

It has **not** been run against the real 500M checkpoint: that is a ~2 GB download and the development
machine had 435 MB free. Run it on Colab with a GPU.

### Implementation rule

The notebook source contains **zero backslash escapes** (verified programmatically). Blank output lines
use `print()`; multi-line messages use triple-quoted strings with real newlines. The generator is
`scratchpad/gen_timesfm.py`; keep that rule if regenerating.

## How To Run

1. Open `notebooks/final_timesfm.ipynb` in Colab with a **GPU** runtime
   (`Runtime -> Change runtime type -> GPU`). The 500M checkpoint is slow on CPU.
2. Run All. The install cell upgrades `transformers` only if TimesFM is missing.
3. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/` or update `DATA_PATH_CANDIDATES`.

## Reproducibility Notes

- `SEED = 2021` seeds torch/numpy. TimesFM is deterministic given a context — it emits mean and
  quantiles directly rather than sampling — so results are exactly reproducible, unlike Moirai.
- No weights are saved; the checkpoint lives in the HuggingFace cache.
- The untouched test split is evaluated exactly once.
- Leakage is only possible if this plant's data appeared in TimesFM's pretraining corpus. It is
  proprietary 2024 industrial data, so contamination is very unlikely but cannot be proven absent —
  worth one sentence of acknowledgement in the write-up.
