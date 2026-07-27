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
| DLinear | windowed | — pending full run — | | | | | |
| N-BEATS | windowed | — pending full run — | | | | | |

¹ SARIMA's CV-train mean/std is dominated by fold 1's fit MSE of 247.9 (vs. 36–106 for folds 2–5) — treat this mean±std as unstable, not a clean estimate.
² Hybrid's CV-val mean/std is dominated by a single catastrophic fold (fold 5 val MSE = 3572.9, vs. 11.8–45.8 for the other folds) — see fold table below and [`caveats.md`](caveats.md).

**Numeric pattern**: within the "windowed" family (LSTM/GRU/Transformer), test MSE clusters tightly around 2.3–2.4. Within the "recursive" family (MA/AR/ARIMA/SARIMA/Hybrid), test MSE ranges 11.6–28.8, roughly 5–12× higher. **Do not present this gap as "neural nets are 5–12× more accurate" without the caveat in `caveats.md`** — a large part of it is that the recursive family is solving a strictly harder task (a real 1152-step-ahead iterated forecast with compounding error, vs. a walk-forward one-step forecast that's handed the true recent history every time).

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

- **DLinear** (`DLinear/notebooks/final_dlinear.ipynb`) and **N-BEATS** (`NBeats/notebooks/final_nbeats.ipynb`) have **no executed final numbers** — both notebooks are built, logic-validated via reduced-scale smoke tests, but have not been run at their full configured `epochs=200` (and N-BEATS's full `stacks=30`). Running them (ideally on a Colab GPU, especially for N-BEATS given its ~26.6M parameters) is the natural next step.
- Once real numbers exist for DLinear/N-BEATS, natural follow-ups: (1) add their fold validation-MSE lists to `statistical_test.ipynb`'s significance analysis, (2) add them to `summary.ipynb`'s comparison (after resolving the save-path convention mismatch noted above), (3) decide whether they belong in the "windowed" family's tight 2.3–2.4 test-MSE cluster or not — since they use `seq_len=96` rather than LSTM/GRU's 1-step lookback, their result could plausibly differ from that cluster in either direction.
