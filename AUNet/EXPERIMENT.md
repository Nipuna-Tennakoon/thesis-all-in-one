# AUNET Experiment: Biomass Heater Inlet Temperature Forecasting

This document describes the thesis experiment notebook `notebooks/final_aunet.ipynb`.

**There is no vendored source tree in this folder.** The AUNET authors do not publish an
implementation, so the model is written from the paper — Habib, Alam & Uddin, *"AUNET (Attention-Based
Unified Network): Leveraging Attention-Based N-BEATS for Enhanced Univariate Time Series Forecasting"*,
IEEE Access vol. 13, pp. 95184–95217, 2025, DOI 10.1109/ACCESS.2025.3574459 — specifically its
Section IV-A (Model Architecture), Section IV-B / Algorithm 1 (procedure), and Section IV-C
(Integration of Attention Mechanism). The N-BEATS half is carried over from
`../NBeats/notebooks/final_nbeats.ipynb`.

## Objective

Forecast the next value of:

- **Average T.F. Heater Serpentine Coil Inlet Temperature**

using AUNET, extending the same evaluation protocol used for the LSTM, GRU, Transformer, DLinear,
N-BEATS, PatchTST and TimeMixer experiments in this repository so results are directly comparable.

## Model

AUNET is **N-BEATS with multi-head self-attention front-loaded into every block**. The basis-expansion
backbone is unchanged; the single architectural addition is an attention sublayer placed *before* the
block's fully-connected stack, wired residually.

```
block input  (original window, or the residual left by the previous block)
    |
    +-- Multi-Head Self-Attention                    <-- the AUNET addition
    +-- Residual connection:  x' = x + Attention(x)
    |
    +-- `layers` fully-connected layers, ReLU, dropout
    |
    +-- Linear projection to theta, split by the basis function into:
          backcast  g_b(theta_b)  -> subtracted from the residual passed to the next block
          forecast  g_f(theta_f)  -> added to the running global forecast
```

Blocks are chained into a residual stack; the global forecast is `Y_hat = sum_j g_f_j(theta_f_j)`.

The paper's motivation for the change is that plain N-BEATS has **no temporal mechanism at all** — no
recurrence, no convolution, no attention — and so models temporal structure only implicitly, through
the position-indexed weights of its fully-connected layers. Attention lets each block re-weight
individual lagged timesteps before any feature extraction happens.

### Why the attention sublayer needs an embedding

The block operates on a window of **scalar** observations, so there is no channel dimension for
attention to work in. Each timestep is therefore embedded to `attn_d_model` by a shared
`Linear(1, d_model)`, attended over, and projected back to a scalar by `Linear(d_model, 1)` so the
paper's residual formula `x + Attention(x)` is shape-compatible with the block input.

Two residuals are in play and they are not the same thing:

- an **inner** residual plus `LayerNorm` inside the attention sublayer — standard practice, stabilises
  training;
- the **outer** residual `x + attention_output` — the one the paper writes down explicitly.

### No causal mask, and that is correct

Causal masking exists to stop a token attending to future tokens *within a sequence the model must also
predict*. Here attention operates strictly inside the look-back window, and
`build_sequences_from_scaled` places the target strictly **after** the window, so no window ever
contains its own label. Every timestep the attention sees is legitimately observed history. This is the
same reasoning that lets PatchTST attend bidirectionally across its patches.

### Inherited N-BEATS convention: the window is reversed

`AUNet.forward` flips the input window (`x.flip(dims=(1,))`) before the first block, so internal token
0 is the **most recent** observation and token `i` is lag `i + 1`. This is the vendored N-BEATS
convention and is kept so that `use_attention = False` reproduces that notebook exactly. The
attention-weight figure relabels its axes back to physical lags.

## The ablation switch — the reason this notebook is structured this way

Setting **`use_attention = False`** recovers plain N-BEATS. Verified, not assumed:

| Check | Result |
|---|---|
| Parameter count vs `final_nbeats.ipynb` model at the same config | **5,654 == 5,654** |
| `state_dict` keys identical | **yes** |
| Max absolute forward-output difference under identical weights | **0.000e+00** |

So the attention ablation is a one-line change *inside a single notebook*, under a byte-identical
protocol. That is the only clean way to attribute a difference in accuracy to the attention mechanism
rather than to incidental differences between two separately written notebooks. Run the notebook twice,
changing nothing but that flag, and report both rows.

## Hyperparameters

**All hyperparameters live in one clearly-marked cell**, as in the PatchTST and TimeMixer notebooks.

| Group | Parameters | Default |
|---|---|---|
| **Scaling** | `scaler_mode` | **`'train_only'`** — see "Scaling and data leakage" below |
| Windowing | `seq_len`, `pred_len` | `10`, `1` |
| Backbone | `stacks`, `layers`, `layer_size`, `basis` | `2`, `1`, `128`, `'generic'` |
| Attention | `use_attention`, `n_heads`, `attn_d_model`, `attn_dropout`, `pe` | `True`, `4`, `32`, `0.0`, `'none'` |
| Regularization | `dropout`, `weight_decay` | `0.25`, `0.0` |
| Optimization | `lr`, `lr_schedule`, `batch_size`, `epochs`, `grad_clip_norm`, `loss_name` | `1e-4`, `'nbeats_step'`, `64`, `200`, `1.0`, `'mse'` |
| Early stopping | `use_early_stopping`, `patience` | `False`, `10` |
| Interpretability | `attn_plot_windows` | `500` |
| Seed | `random_seed` | `2021` |

At the defaults the model has **14,424 trainable parameters** — 8,770 in the attention sublayers
(60.8 %) and 5,654 in the N-BEATS backbone (39.2 %). That is in line with PatchTST (~16.8 k) and
TimeMixer (~58 k).

### Why these defaults are NOT the paper's

The defaults start from the **retuned** N-BEATS configuration recorded in `../docs/results.md`, not from
AUNET's published configuration. The reason is in `../docs/caveats.md` §4a: N-BEATS at its paper-default
generic size (30 stacks × 4 layers × 512 units, ~26.6 M parameters) **overfit this dataset badly** —
train MSE ≈ 0.26 against test MSE ≈ 3.10. This dataset is 5,760 rows, univariate, one step ahead.
Published capacities tuned on large multivariate long-horizon benchmarks are upper bounds to be
reduced, not recommended settings.

For reference, the paper's own Optuna search (50 trials, 31 pruned early) selected **8 attention heads,
128 hidden units, dropout 0.261, 2 dense layers, L2 1.95e-6, learning rate 0.000352**, with early
stopping at patience 10, learning rate halved on a 3-epoch validation plateau, batch size 32, converging
in 34–35 epochs. Every one of those is reachable from the hyperparameter cell.

### Four deliberate departures from the paper, each switchable

1. **`use_attention = False` recovers plain N-BEATS** — the ablation switch described above.

2. **`pe = 'none'` by default: faithful to the paper, but a genuine weakness.** The paper describes the
   block as `input -> multi-head self-attention -> residual -> 4 dense layers` and never mentions
   positional encoding. **Self-attention without positional encoding is permutation-invariant over its
   tokens**: the sublayer can re-weight timesteps by *value* but cannot distinguish lag 1 from lag 9.
   (The block as a whole remains order-aware, because the fully-connected layers that follow are
   position-indexed linear maps — but the attention itself is not.) `'learned'` and `'sincos'` are
   provided as the obvious fix.

   **This is empirically visible.** In a 3-epoch validation run at `pe = 'none'`, block 1's mean
   attention received per lag came out at `0.0998 … 0.1001` against a uniform baseline of `0.1000` —
   i.e. essentially flat, exactly as the permutation-invariance argument predicts. Block 2 showed mild
   structure (`0.088 … 0.105`). **Re-running with `pe = 'learned'` is the single most important
   ablation in this notebook**, and reporting the flat `pe='none'` map alongside it is a legitimate
   finding about the architecture as published rather than a failed experiment.

3. **`loss_name = 'mse'` by default, though the paper reports MAE as optimal for AUNET.** MSE keeps the
   training objective aligned with the metric every other model in this thesis is compared on. Set
   `loss_name = 'mae'` to reproduce the paper's choice; note that doing so makes the training objective
   differ from the headline reporting metric.

4. **`attn_d_model = 32`, not 128.** The paper's tuned "128 hidden units" is the width of the *dense*
   layers (`layer_size`); it never states an attention width, so this is a design decision made here
   rather than a reproduction. It matters more than it looks: at `attn_d_model = 128`, two blocks over a
   10-step window cost **133,378 attention parameters on top of a 5,654-parameter backbone — 95.9 % of
   the entire model**. The probe cell prints the split and warns when attention exceeds 4× the backbone
   (verified: the warning fires at 128, reporting `23.6x`).

## Scaling and data leakage

**This notebook does not scale the series before the chronological split, and that is a deliberate
departure from every other notebook in this repository.**

`final_lstm`, `final_gru`, `final_dlinear`, `final_nbeats`, `final_patchtst` and `final_timemixer` all do:

```python
scaler = MinMaxScaler(feature_range=(0, 1))
scaled = scaler.fit_transform(values).flatten()   # fitted on ALL 5760 rows
...
development_values = scaled[:training_sample]     # split happens AFTER
untouched_test_values = scaled[training_sample:]
```

The scaler is fitted **before** the split, so its `data_min_` / `data_max_` are computed over the whole
series including the untouched test block and every future validation fold. Those two statistics then
enter training through every scaled input value — **information leakage from the test set into the
training pipeline**. At deployment you cannot know the min and max of data you have not yet observed.

### The fix, and why a separate test-set scaler is not the fix

The correct procedure is **fit on training rows only, then transform** validation/test rows with that
same fitted scaler. Fitting a *second, independent* scaler on the test block would not solve the problem:
it would still be derived from data unavailable at deployment, and it would additionally feed the model
inputs normalised differently from those it trained on — a distribution mismatch on top of the leakage.

Because this experiment uses expanding-window CV, that has to happen **inside the fold loop**:

| Stage | Scaler fitted on | Applied to |
|---|---|---|
| CV fold *k* | that fold's training blocks | that fold's training + validation blocks |
| Final model | the full 80 % development set | development set + untouched 20 % test set |

Metrics remain on the original temperature scale, inverse-transformed with whichever scaler produced that
split's inputs (`evaluate_actual_scale` now takes the scaler as an explicit argument rather than reading
a global, which is what keeps the per-fold scalers honest).

### `scaler_mode` — measure the leakage rather than assert it

- **`'train_only'` (default)** — the leak-free procedure above.
- **`'global'`** — the original all-rows behaviour, retained *specifically* so the two can be run back to
  back and the effect reported as a number. Prints a loud warning banner when selected.

### What it actually measured on this dataset

Run at 3 epochs, both modes:

| | Global scaler (leaky) | Development-only scaler |
|---|---|---|
| `data_min_` | 201.85 °C | 201.85 °C |
| `data_max_` | 224.20 °C | 224.20 °C |
| Test rows outside the development range | — | **0 of 1152 (0.0 %)** |

**The two ranges coincide exactly**, because the 80 % development block happens to contain both the
series-wide minimum and maximum (test block range: 202.05–223.70 °C, strictly inside). So for *this*
split the leakage is very nearly **numerically inert**: test MSE was 2.5272 under both modes, and CV
validation MSE differed only in the third decimal (4.1513 vs 4.1543).

That is a useful, reportable result and it should be stated plainly rather than dressed up:

- **The leakage was real but almost harmless here.** The correction changes the numbers by ~0.07 % on CV
  validation and not at all on the test set.
- **The fix is still necessary.** That the development set bounds the test set is something you can only
  discover *after* looking at the test set — which is precisely what you are not allowed to do. The
  procedure has to be correct independently of whether it happened to matter.
- **The per-fold effect is non-zero.** Early folds have genuinely narrower views: fold 1 trains on
  [202.95, 224.15] °C and **9 of 768 validation rows (1.2 %) fall outside it** (scaled span
  [−0.052, 0.998]); fold 2 has 1 of 768. Folds 3–5 have none.
- **This finding does not transfer.** It is a property of this particular 40-day acquisition. On a series
  where the operating point drifts upward, or on a longer holdout, the same leakage could matter a great
  deal.

### Two consequences that are correct behaviour, not bugs

1. **Scaled validation/test values fall outside `[0, 1]`.** A scaler fitted on 768 rows knows nothing
   about later excursions. The fold loop prints how many values fall out of range so this is visible
   rather than silent. Values are **not clipped** — clipping would discard exactly the information that
   makes the evaluation honest.
2. **Fold metrics may get worse, especially fold 1.** A worse number obtained without leakage is a better
   result than a good number obtained with it.

### Consequence for the rest of the thesis

**The other notebooks still use the global scaler, so their published metrics in `../docs/results.md`
carry this leakage.** Given the measurement above the practical impact is likely negligible on this
dataset, but it should be (a) disclosed in the write-up and (b) ideally corrected in the other notebooks
before the final comparison table is assembled — otherwise AUNET is being evaluated under a stricter
protocol than the models it is compared against, which biases the comparison *against* AUNET.

## Data Source

- CSV path: `drive/MyDrive/MSC Research Thesis/final_df_002.csv` (Colab), with local fallback paths
  commented in the notebook.
- Target column: `Average T.F. Heater Serpentine Coil Inlet Temperature`

## Methodology

### 1. Preprocessing

- Load CSV and keep the target temperature column.
- Fill missing values with `0`.
- **Keep the raw temperatures.** Scaling to `[0, 1]` with `MinMaxScaler` happens per split, inside the
  fold loop — see "Scaling and data leakage" above. There is no RevIN-style per-window normalization in
  AUNET (unlike PatchTST and TimeMixer, which would be partly insulated from this issue by construction).
- Build sliding windows of length `seq_len` mapping to `pred_len` future steps, shaped
  `[n, seq_len]` → `[n, pred_len]`.

### 2. Chronological Split Strategy

- Outer split: first `80%` development, last `20%` untouched test.
- Inner split on development set: `6` equal chronological blocks.
- Expanding-window CV: `5` folds.
  - Fold 1: block 1 train, block 2 validate
  - Fold 2: blocks 1-2 train, block 3 validate
  - ...
  - Fold 5: blocks 1-5 train, block 6 validate
- Sliding windows are built independently within each fold's train/validation block, so no window
  crosses a fold boundary.

### 3. Training Configuration

- `batch_size = 64`, `epochs = 200` (matching every other notebook in this thesis)
- Optimizer: Adam, `lr = 1e-4`, optional `weight_decay`
- Gradient-norm clipping at `1.0` (kept from `../NBeats/experiments/trainer.py`)
- Loss: MSE (or MAE via `loss_name`)
- No shuffling of mini-batches (chronological order preserved)
- Three learning-rate schedules, selected by `lr_schedule`:

| Value | Behaviour |
|---|---|
| `'nbeats_step'` *(default)* | `lr` halves every `epochs // 3` epochs — the N-BEATS notebook's recipe, so the ablation differs from N-BEATS in the attention sublayer only |
| `'aunet_plateau'` | `lr` halves after `plateau_patience` epochs without validation improvement — the AUNET paper's schedule. Falls back to constant `lr` when no validation set is supplied (i.e. during the final full-development fit) |
| `'none'` | constant `lr` |

- Optional early stopping on validation loss with best-weight restore (default **off**, so the
  fixed-epoch protocol stays comparable to the other notebooks)
- Metrics: MSE, RMSE, MAE on the original temperature scale

### 4. Evaluation

The notebook reports:

- Fold-wise train/validation metrics on original scale
- Mean and std CV metrics summary
- Final training on the full development set
- Final untouched holdout test metrics

## Visualization

IEEE-style figures (Times New Roman, 8 pt, 300/600 dpi), matching the other notebooks:

- Fold-wise train vs validation MSE
- Final training convergence curve
- Holdout actual vs predicted series (normalized and original scales)
- Zoomed holdout views (first 500 and first 200 samples)
- **Per-fold learning curves** (train vs validation loss per epoch, log-scale) — overfitting
  diagnostic, as in the PatchTST and TimeMixer notebooks
- **Attention-weight figure** — see below

### The attention figure (unique to this notebook)

Two panels, plus a numeric table so the values can be quoted in the write-up:

- **Left:** block 1's mean attention matrix, averaged over heads and over `attn_plot_windows` holdout
  windows. Row *i* is the distribution over which lags the model read from when processing lag *i*.
  Axes are relabelled from the internal reversed indexing back to physical lags.
- **Right:** mean attention **received** per lag (column means), one line per block, with the uniform
  `1/seq_len` baseline drawn for reference. This is the direct answer to "which of the previous ten
  readings mattered?"

This is the figure that justifies AUNET over plain N-BEATS for a control-engineering audience, and no
other model in this thesis can produce it. Weights are captured via `set_attention_capture(model, True)`
so that training and the per-fold metric passes never accumulate `[B, H, L, L]` tensors. The cell
skips itself automatically when `use_attention = False`.

**Read it honestly:** under `pe = 'none'` a near-uniform map is the *expected* outcome, not a bug — see
departure 2 above.

## Verification status

**The notebook is verified end-to-end against the real dataset.** Not yet run at the configured
`epochs = 200`, so **there are no final metrics for AUNET yet** — do not quote any.

What was checked:

- **Full pipeline at 3 epochs on the real `final_df_002.csv`** (5-fold CV, final fit, every figure,
  the attention table): all 37 cells executed cleanly.
- **Every switchable path smoke-run at reduced epochs:** `scaler_mode` in `{'train_only','global'}`;
  `use_attention=False`; `pe` in `{'none','learned','sincos'}`; `loss_name` in `{'mse','mae'}`;
  `lr_schedule` in `{'nbeats_step','aunet_plateau','none'}`; `use_early_stopping=True` (confirmed firing
  at epochs 3–5 with patience 1); `n_heads=8, attn_d_model=128, stacks=3, layers=4`; `seq_len=96`.
  All clean.
- **All 9 assertion guards fire** with legible messages: `attn_d_model % n_heads`, `seq_len >= 2`,
  `stacks >= 1`, `layers >= 1`, `basis == 'generic'`, `pe` membership, `loss_name` membership,
  `lr_schedule` membership, `scaler_mode` membership. The `scaler_mode='global'` warning banner was
  confirmed to print.
- **Leakage fix verified end to end:** no reference to a pre-split global scaler remains in any code
  cell; per-fold out-of-range diagnostics print as expected (fold 1: 9/768 validation rows outside the
  fitted range); both `scaler_mode` values produce self-consistent original-scale metrics.
- **Ablation equivalence:** `use_attention=False` matches the N-BEATS notebook's model exactly (5,654
  params, identical `state_dict` keys, 0.000e+00 output difference).
- **Attention sublayer correctness:** weights shaped `[B, heads, L, L]`, softmax rows sum to 1, all
  finite; **28/28 attention parameters receive finite gradients**; capture toggle clears its buffer.
- **Learning capacity:** overfits a single batch cleanly, 2.14 → 0.074 over 200 steps.
- **Capacity warning:** fires at `attn_d_model=128`, correctly reporting `23.6x the backbone`.

## How To Run

1. Open `notebooks/final_aunet.ipynb` in Google Colab (recommended) or Jupyter.
2. Ensure `final_df_002.csv` exists at `MyDrive/MSC Research Thesis/` (Colab) or uncomment a local
   fallback path in `DATA_PATH_CANDIDATES`.
3. Adjust the **Hyperparameters** cell if desired.
4. Run cells top to bottom.
5. Collect CV and final holdout metrics from notebook outputs.

**Runtime:** the 3-epoch validation run of the whole pipeline completed in well under a minute on CPU,
so `epochs = 200` is on the order of an hour on CPU and much less on GPU — comparable to PatchTST and
far cheaper than N-BEATS at paper defaults.

### Recommended run sequence

Run these four, in this order, and report all four rows. Together they answer "does attention help, and
does it need positional information?" — which is the actual research question, not just "what is
AUNET's MSE?"

| Run | `scaler_mode` | `use_attention` | `pe` | Purpose |
|---|---|---|---|---|
| 0 | `'global'` | `False` | — | **Protocol check.** Reproduces the original N-BEATS conditions exactly (leaky scaler, no attention), so it should land near **test MSE 2.3537** from `docs/results.md`. If it does not, something in the environment differs and that must be resolved before interpreting anything else. |
| 1 | `'train_only'` | `False` | — | Plain N-BEATS under the corrected protocol. Run 0 vs run 1 isolates **the cost of removing the leakage**. |
| 2 | `'train_only'` | `True` | `'none'` | AUNET as published. Run 1 vs run 2 isolates **the contribution of attention**. |
| 3 | `'train_only'` | `True` | `'learned'` | AUNET with the positional-encoding fix. Run 2 vs run 3 isolates **the contribution of positional information**. |
| 4 | `'train_only'` | `True` | `'none'`, `seq_len = 96` | Attention given a longer window to work with. |

Each consecutive pair changes exactly one thing, so every difference is attributable. Report all five
rows; runs 0 and 1 are cheap (no attention) and runs 2–4 are the substantive ones.

## Reproducibility Notes

- `random_seed = 2021` seeds torch/numpy/CUDA (same seed as the PatchTST and TimeMixer notebooks).
- The workflow is time-order preserving (no random data shuffling).
- The untouched test split is never used during inner cross-validation.
- Shared split protocol and metrics support direct comparison against every other notebook in this
  repository.
- Save cells are present but **commented out**, following the convention of the other notebooks. They
  use a `_10min` suffix rather than the misleading `_2min` inherited convention — `final_df_002.csv` is
  10-minute data (see `../docs/caveats.md` §2a). The saved scaler parameters are `final_scaler`'s, i.e.
  fitted on the **80 % development set only** under `scaler_mode='train_only'`. Anything reloading this
  model must transform new data with exactly those stored values and **must never refit on the new
  data** — refitting would reintroduce the leakage this notebook exists to remove.

## Expectation management

`../docs/results.md` records that the seven trained models in the windowed family cluster within
**2.33–2.59** test MSE, and that zero-shot Chronos reaches 2.68 having never seen the series — a ~15 %
band across recurrence, attention, linear decomposition, basis expansion, patching and all-MLP mixing.
The most consistent explanation is that this one-step-ahead task sits close to its noise floor: the
target's PACF shows a single dominant spike at lag 1 of ≈ 0.95 with no significant higher-order terms.

AUNET is therefore **unlikely to break away**. The paper's headline "margins exceeding 87 %" is measured
against its own N-BEATS baseline, whose ablation table shows plain self-attention + N-BEATS producing
near-flat predictions at MAPE 19.59 % — a weak comparator. The paper's own stated limitations are also
relevant here: quadratic attention cost, sensitivity to hyperparameters, a tendency to overfit small
datasets despite early stopping, and the authors' own note that "in data-scarce settings, simpler models
like ARIMA may outperform it."

The value of this experiment is consequently **not** a hoped-for accuracy win. It is (a) a clean,
protocol-matched measurement of what front-loaded attention contributes to a basis-expansion forecaster
on real industrial control-loop data, (b) the positional-encoding finding, and (c) the per-lag attention
attribution figure, which is directly useful to a control engineer and which nothing else in this thesis
provides. Report whatever the numbers say.
