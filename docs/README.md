# Project Knowledge Base — Thesis: Biomass Heater Inlet Temperature Forecasting

This folder is a standing knowledge base for **any agent** (or the author) picking up this repository. Read this before re-exploring notebooks — most of what you'd learn by reading every script is already distilled here. (Previously named `agent_mem/`.)

## Files in this folder

- [`overview.md`](overview.md) — the research idea, dataset, repo map, and the experimental protocol shared by every model.
- [`models.md`](models.md) — architecture, hyperparameters, and code location for every model that has been tried (statistical, hybrid, deep learning).
- [`results.md`](results.md) — every metric actually produced so far, the cross-model statistical significance testing, the cross-interval generalization test, and the comparison tooling.
- [`caveats.md`](caveats.md) — methodological traps, stale artifacts, naming drift, and open/pending work. **Read this before citing or comparing numbers across model families.**

## One-paragraph summary

The thesis forecasts **one-step-ahead** biomass heater serpentine coil inlet temperature (**10-minute** sampling, 5760 rows) using a strict chronological evaluation protocol: an 80/20 development/untouched-test split, and 5-fold expanding-window cross-validation inside the development set. The same split, the same original-scale MSE/RMSE/MAE metrics, and the same IEEE-style plotting are reused verbatim across every model notebook so results are (mostly — see [`caveats.md`](caveats.md)) comparable. Models tried so far, in the order they were added: classical statistical baselines (MA, AR, ARIMA, SARIMA), a Hybrid LSTM+ARIMA residual model, LSTM, GRU, a Transformer encoder, DLinear, N-BEATS, PatchTST, and TimeMixer. (TimeXer was investigated and rejected as inapplicable to univariate data — see [`models.md`](models.md).)

## Current state at a glance

| Model | Executed? | Untouched test MSE |
|---|---|---|
| MA / AR / ARIMA / SARIMA | yes | 28.82 / 14.92 / 14.82 / 14.67 |
| Hybrid LSTM+ARIMA | yes | 11.61 |
| LSTM / GRU / Transformer | yes | 2.33 / 2.36 / 2.37 |
| DLinear | yes | 2.53 |
| N-BEATS | yes (after retune) | 2.35 |
| PatchTST | yes | 2.59 |
| **TimeMixer** | **no — built & validated, not run at `epochs=200`** | — |
| TimeXer | rejected — inapplicable to univariate | — |

The two families are **not** directly comparable (recursive vs. windowed evaluation) — see [`caveats.md`](caveats.md) §1 before quoting that table.

## If you are an agent starting fresh here

1. Read `overview.md` for the protocol, then `models.md` for whichever model you're about to touch.
2. Check `caveats.md` **before** trusting any saved `.csv`/`.npz` in `models/` — they're stale artifacts from an earlier pipeline iteration with a different target-column name, cadence, and date range. Also note the `_2min` filename suffix is misleading (§2a).
3. Check `results.md`'s "pending" section before assuming TimeMixer has final numbers — as of this writing it doesn't.
4. Before adding another architecture from the long-horizon-forecasting literature, read `caveats.md` §4a: paper-default model sizes overfit badly on this small dataset.
5. Update these files when you add a model, re-run an experiment, or discover something that would have saved you time.
