# Results, Significance Testing, and Comparison Tooling

All MSE/RMSE/MAE below are on the **original temperature scale** (°C / °C²), read directly from each notebook's executed cell outputs (not re-derived). "CV val" = mean±std across the 5 expanding-window validation folds. Read [`caveats.md`](caveats.md) before drawing conclusions from the table — **the statistical-model and Hybrid rows are not evaluated the same way as the neural-model rows** (recursive multi-step vs. windowed one-step; see there for why this matters).

## Headline test-set numbers (untouched 20% holdout, evaluated once)

| Model | Eval regime | CV train MSE | CV val MSE | Final dev-train MSE | **Untouched test MSE** | Test RMSE | Test MAE |
|---|---|---|---|---|---|---|---|
| MA (window=4) | recursive | 2.5253 ± 0.1393 | 21.0146 ± 12.9741 | 2.4479 | **28.8205** | 5.3685 | 4.5202 |
| AR (lag=5) | recursive | 2.9638 ± 0.1807 | 16.3395 ± 3.6887 | 2.9350 | **14.9181** | 3.8624 | 3.0539 |
| ARIMA(1,0,5) | recursive | 2.9350 ± 0.1853 | 16.1966 ± 3.5844 | 2.9135 | **14.8248** | 3.8503 | 3.0387 |
| SARIMA(1,0,5)(1,1,1,120) | recursive | 102.478 ± 85.53¹ | 17.0160 ± 3.9057 | 30.3163 | **14.6664** | 3.8297 | 3.0042 |
| Hybrid LSTM+ARIMA | recursive | 2.9551 ± 0.1575 | 732.66 ± 1587.8² | 2.9173 | **11.6144** | 3.4080 | 2.6601 |
| LSTM | windowed | 3.0064 ± 0.1829 | 2.9989 ± 0.5988 | 2.9001 | **2.3283** | 1.5259 | 0.9858 |
| GRU | windowed | 3.0500 ± 0.2129 | 3.0362 ± 0.6079 | 2.9094 | **2.3612** | 1.5366 | 1.0060 |
| Transformer | windowed | 3.0223 ± 0.2665 | 3.4451 ± 1.3772 | 2.8079 | **2.3690** | 1.5392 | 0.9906 |
| DLinear | windowed | 3.0065 ± 0.1466 | 3.3636 ± 0.7817 | 2.8914 | **2.5272** | 1.5897 | 1.0331 |
| N-BEATS | windowed | 2.7999 ± 0.1909 | 3.0154 ± 0.6509 | 2.8027 | **2.3537** | 1.5342 | 0.9906 |
| PatchTST | windowed | 2.7862 ± 0.2027 | 3.1235 ± 0.5469 | 2.8548 | **2.5899** | 1.6093 | 1.0745 |
| TimeMixer | windowed | — pending full run — | | | | | |

¹ SARIMA's CV-train mean/std is dominated by fold 1's fit MSE of 247.9 (vs. 36–106 for folds 2–5) — treat this mean±std as unstable, not a clean estimate.
² Hybrid's CV-val mean/std is dominated by a single catastrophic fold (fold 5 val MSE = 3572.9, vs. 11.8–45.8 for the other folds) — see fold table below and [`caveats.md`](caveats.md).

**Numeric pattern**: within the "windowed" family (LSTM/GRU/Transformer/DLinear/N-BEATS/PatchTST), test MSE clusters tightly around **2.33–2.59** — a spread of ~11%, i.e. the six architectures are effectively tied on this dataset. Within the "recursive" family (MA/AR/ARIMA/SARIMA/Hybrid), test MSE ranges 11.6–28.8, roughly 4.5–12× higher. **Do not present this gap as "neural nets are 4.5–12× more accurate" without the caveat in `caveats.md`** — a large part of it is that the recursive family is solving a strictly harder task (a real 1152-step-ahead iterated forecast with compounding error, vs. a walk-forward one-step forecast that's handed the true recent history every time).

**On the windowed family being tied**: N-BEATS (2.3537) and LSTM (2.3283) are separated by ~1% on test MSE, well inside the fold-to-fold noise visible in the CV std columns. Even the widest gap in the family — LSTM 2.3283 vs. PatchTST 2.5899, ~11% — is smaller than PatchTST's own CV validation std (±0.55 on a mean of 3.12). The honest reading is that *the architecture barely matters here* — a one-step-ahead forecast on a smooth, slow-moving 10-minute temperature signal is close to its noise floor, and even the trivial-lookback LSTM saturates it. This is a legitimate and reportable thesis finding, but it should be stated as "no significant difference among modern architectures on this task" rather than ranking them.

Note also that the ranking **inverts** between CV and test: PatchTST has the *best* CV train MSE (2.7862) and a mid-pack CV validation MSE, yet the *worst* test MSE of the windowed family. That instability is itself evidence for the "no real separation" reading — with 5 folds and one holdout, the ordering is not reproducible.

### As-run configurations for the newest executed models

Some differ from what the notebooks originally shipped with, so quote these, not the paper defaults:

- **DLinear**: `seq_len=96, pred_len=1, kernel_size=25, epochs=200, batch_size=32`, Adam `lr=1e-3`.
- **N-BEATS**: `seq_len=10, pred_len=1, stacks=2, layers=1, layer_size=128, dropout=0.25, epochs=200, batch_size=64`, Adam `lr=1e-4`. This is a **heavily reduced** version of the paper-default generic config the notebook shipped with (30 stacks × 4 layers × 512 units, ~26.6M params, `seq_len=96`), which overfit: train MSE ≈ 0.26 vs test MSE ≈ 3.10. After the retune, train (2.8027) and test (2.3537) are consistent — no overfitting gap. Dropout had to be added to `NBeatsBlock` by hand because the vendored implementation has none.
- **PatchTST**: ran **unmodified at the shipped defaults** — `seq_len=96, pred_len=1, patch_len=16, stride=8` (→ `patch_num=12`), `e_layers=3, n_heads=4, d_model=16, d_ff=128`, `dropout=0.3, fc_dropout=0.3`, `revin=True`, `epochs=200, batch_size=64`, Adam+OneCycleLR `max_lr=1e-4`, **16,833 params**. No retune was needed: train (2.8548) and test (2.5899) are consistent, confirming that the deliberately small default (chosen after the N-BEATS lesson) was the right call.

## Fold-level detail (worth knowing before re-running significance tests)

- **Hybrid**, per-fold validation MSE: `[19.03, 13.71, 45.83, 11.82, 3572.91]` — fold 5 is a clear outlier by ~2 orders of magnitude. Root cause not diagnosed in the notebook; likely the recursive LSTM forecast diverging over a 768-step horizon for that particular fold's training window, compounded by whatever ARIMA order `auto_arima` picked for that fold (`(0,1,1)`).
- **SARIMA**, per-fold train MSE: `[247.92, 106.14, 72.93, 48.89, 36.52]` — decreasing monotonically as more training data becomes available (fold 1 has the least data and the seasonal period is 120 steps, so a short fold-1 training window is a poor fit for that seasonal order).
- **LSTM/GRU/Transformer** fold-level MSEs are all in a tight, unremarkable 2.3–3.7 range — no outlier folds.

## Cross-model statistical significance testing — `statistical_test.ipynb` (root)

Input: each model's 5 **per-fold validation MSE** values (not test MSE), hard-coded as Python lists in the notebook — for the 8 models that existed when this was last run (**MA, AR, ARIMA, SARIMA, LSTM, GRU, Hybrid, Transformer** — DLinear/N-BEATS are not in this analysis yet).

- **Friedman chi-square = 26.7333, p = 0.000372** → rank-based, non-parametric, repeated-measures test says the 8 models are **not** all equal.
- **One-way ANOVA F = 1.032, p = 0.428** → **not significant** — apparently contradicts Friedman. Reason: Hybrid's fold-5 outlier (3572.9) massively inflates within-group variance, crippling the parametric F-test's power. Friedman is rank-based and unaffected by the outlier's *magnitude* (only its rank). **Lesson for future significance testing on this data: prefer rank-based/non-parametric tests, or explicitly flag/exclude the Hybrid fold-5 outlier before running variance-sensitive tests (ANOVA, Tukey HSD).**
- Ranking by mean validation MSE (best → worst): **LSTM (2.999) < GRU (3.036) < Transformer (3.445) ≪ ARIMA (16.197) < AR (16.340) < SARIMA (17.016) < MA (21.015) ≪ Hybrid (732.66, outlier-inflated — median is actually 19.03, more representative)**.
- **Post-hoc: best model (LSTM) vs. each other model**, Wilcoxon signed-rank, Holm-corrected across 7 comparisons → **none individually significant at α=0.05** (n=5 folds per model is a small paired sample; low power after multiple-comparison correction).
- **Separate pairwise paired t-test matrix (uncorrected)** — several neural-vs-classical pairs reach very low raw p-values: `SARIMA vs Transformer p=0.00043`, `ARIMA vs Transformer p=0.00047`, `AR vs Transformer p=0.00055`, `ARIMA vs LSTM p=0.00078`, `AR vs LSTM p=0.00085`, `ARIMA vs GRU p=0.00085`, `AR vs GRU p=0.00093`. Interpret cautiously: **no multiple-comparison correction was applied to this specific matrix** (unlike the Wilcoxon/Holm analysis above), so these shouldn't be quoted as "significant" without re-correcting (e.g. Holm/BH across all 28 pairs).
- **Tukey HSD** across all 8 models: **no pairwise difference reached significance** — again symptomatic of Hybrid's outlier inflating the pooled variance Tukey HSD relies on.
- **Takeaway for whoever writes the thesis discussion / re-runs this**: the numeric ranking (neural ≪ classical) is consistent and large, but formal significance is fragile at n=5 folds and very sensitive to whether/how the Hybrid outlier is handled. Re-running with DLinear/N-BEATS added, and with the Hybrid fold-5 outlier explicitly addressed (winsorized, excluded, or root-caused and fixed), would substantially strengthen this analysis.

## Cross-model comparison tool — `summary.ipynb` (root)

Reads each model's `summary_metrics.csv` and plots IEEE-style bar charts (test MSE/RMSE/MAE by model). **Expects Drive paths**: `drive/MyDrive/<Model>/summary_metrics.csv` (e.g. `drive/MyDrive/LSTM/summary_metrics.csv`) — a **different convention** than:
- the local `models/` folder some notebooks' commented-out save cells target (`../../models/{model}_summary_2min.csv`), or
- SARIMA's actual local save location (`data/SARIMA/summary_metrics.csv` — the one statistical model whose artifacts really exist on disk in this repo).

As of the last run, **none** of the expected Drive CSVs were found locally, so this notebook only printed a "missing files" report — it has never actually produced a populated comparison chart in this repository snapshot. If you want to run it for real: either (a) point `MODEL_SUMMARY_PATHS` at wherever each model's summary CSV actually lives, or (b) make each model notebook save to the Drive convention this script expects.

## Cross-interval generalization — `second_experiment_interval_eval.ipynb` (root)

Loads the **saved 2-min-trained** LSTM/GRU/Transformer model artifacts from `models/` (`lstm_2min.keras`, `gru_2min.keras`, `transformer_2min_state_dict.pth` + their scaler/meta `.npz` files) and evaluates them **zero-shot** (no retraining) on resampled 4/6/8/10-minute versions of the series (`data/sampling/sampled_{4,6,8,10}min.csv`).

⚠️ These loaded artifacts are the **stale, older-vintage** ones — trained against the target column `T.F. Heater Serpentine Coil Inlet Temperature` (no "Average" prefix). See [`caveats.md`](caveats.md).

Results (RMSE, lower is better; error grows as sampling gets coarser, as expected):

| Interval | LSTM RMSE | GRU RMSE | Transformer RMSE |
|---|---|---|---|
| 4 min | 0.8829 | 0.8914 | 0.8617 |
| 6 min | 1.0414 | 1.0482 | 1.1133 |
| 8 min | 1.2370 | 1.2424 | 1.3546 |
| 10 min | 1.4998 | 1.5043 | 1.5881 |

LSTM is marginally best or tied-best at every interval except 4-min (where Transformer edges ahead); GRU is close behind LSTM throughout; Transformer's degradation is steepest at coarser intervals. Differences are small (~0.01–0.15 RMSE) and no significance test was run on this comparison.

## Pending / not-yet-produced results

- **TimeMixer** (`TimeMixer/notebooks/final_timemixer.ipynb`) has **no executed final numbers**. The notebook is built and validated against the real dataset (a 3-epoch run of the full pipeline — 5-fold CV, final fit, all figures — completed in ~93 s on CPU, so `epochs=200` extrapolates to roughly 1.5–2 h on CPU, much less on GPU). At 3 epochs it already reached test MSE 2.67 with no train/test gap (train 2.81), so the full run should land in the windowed family's band. All optional hyperparameter paths were smoke-verified: both `decomp_method` options, all three `down_sampling_method` options, six `down_sampling_layers`/`window` combinations, `channel_independence=0`, `use_norm=0`, `e_layers=1`, alternative `moving_avg`/`d_model`/`d_ff`, early stopping + best-weight restore, and all four assertion guards firing with clear messages.

**Prediction check (recorded before PatchTST ran, now resolved):** the note here previously predicted PatchTST would land in the 2.3–2.5 band rather than break away. Outcome: **2.5899** — just outside the predicted band, and the *worst* of the windowed family rather than the best. The prediction's substance (no breakaway improvement) held; its optimism about placement did not. Worth keeping as a calibration data point: the newest architecture was not the best one here.

### Follow-ups once TimeMixer has numbers

1. Add the DLinear, N-BEATS, PatchTST, and TimeMixer **fold validation-MSE lists** to `statistical_test.ipynb` — it currently covers only the original 8 models. With the windowed family this tightly clustered (and the CV-vs-test ranking inverting), a paired rank-based test across the 5 folds is the only defensible way to claim any ordering among them.
2. Add all four to `summary.ipynb`'s comparison chart (requires resolving the save-path convention mismatch noted above — none of the four notebooks currently has its save cell uncommented).
3. Re-examine the Hybrid fold-5 outlier before finalizing any significance analysis; it is what makes ANOVA/Tukey disagree with Friedman.
