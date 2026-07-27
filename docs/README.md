# Agent Memory — Thesis: Biomass Heater Inlet Temperature Forecasting

This folder is a standing knowledge base for **any agent** (or the author) picking up this repository. Read this before re-exploring notebooks — most of what you'd learn by reading every script is already distilled here.

## Files in this folder

- [`overview.md`](overview.md) — the research idea, dataset, repo map, and the experimental protocol shared by every model.
- [`models.md`](models.md) — architecture, hyperparameters, and code location for every model that has been tried (statistical, hybrid, deep learning).
- [`results.md`](results.md) — every metric actually produced so far, the cross-model statistical significance testing, the cross-interval generalization test, and the comparison tooling.
- [`caveats.md`](caveats.md) — methodological traps, stale artifacts, naming drift, and open/pending work. **Read this before citing or comparing numbers across model families.**

## One-paragraph summary

The thesis forecasts **one-step-ahead** biomass heater serpentine coil inlet temperature (2-minute sampling) using a strict chronological evaluation protocol: an 80/20 development/untouched-test split, and 5-fold expanding-window cross-validation inside the development set. The same split, the same original-scale MSE/RMSE/MAE metrics, and the same IEEE-style plotting are reused verbatim across every model notebook so results are (mostly — see [`caveats.md`](caveats.md)) comparable. Models tried so far, roughly in the order they were added: classical statistical baselines (MA, AR, ARIMA, SARIMA), a Hybrid LSTM+ARIMA residual model, LSTM, GRU, a Transformer encoder, and — most recently — DLinear and N-BEATS (both added by an agent session, see [`models.md`](models.md) for exact configuration and current run status).

## If you are an agent starting fresh here

1. Read `overview.md` for the protocol, then `models.md` for whichever model you're about to touch.
2. Check `caveats.md` **before** trusting any saved `.csv`/`.npz` in `models/` — some of them are stale artifacts from an earlier pipeline iteration with a different target-column name.
3. Check `results.md`'s "pending" section before assuming DLinear/N-BEATS have final numbers — as of this writing they don't (notebooks exist and are validated, but not yet executed at full scale).
4. Update these files when you add a model, re-run an experiment, or discover something that would have saved you time.
