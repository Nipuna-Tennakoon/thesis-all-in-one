# Caveats, Gotchas, and Open Items

Read this before citing numbers, re-running comparisons, or trusting a saved artifact at face value.

## 1. Two incompatible test-time evaluation regimes (the single most important caveat)

Every model shares the same 80/20 chronological split and the same 6-block/5-fold expanding-window CV — but **how the untouched test set is actually fed to the model at inference time differs by model family**, and this is the primary driver of the large test-MSE gap in `results.md`, not just "model quality":

- **Windowed / teacher-forced family** — LSTM, GRU, Transformer, DLinear, N-BEATS. The test set is turned into sliding windows built directly from the **real** historical values, every time. At every test point the model sees the true recent history and predicts exactly one step ahead. This is walk-forward one-step-ahead evaluation — the easier task.
- **Recursive / iterated family** — AR, MA, ARIMA, SARIMA, and the Hybrid LSTM+ARIMA. The model is fit once at the end of the development set, then asked to forecast the **entire** untouched-test horizon (1152 steps) in a single shot (`.forecast(steps=1152)` for the statsmodels-based models; step-by-step self-feeding for Hybrid's LSTM leg). No real intermediate values are ever given back — errors compound over the full horizon. This is a strictly harder task.

**Implication:** the ~5–12× gap between "windowed" test MSE (≈2.3–2.4) and "recursive" test MSE (≈11.6–28.8) is largely a protocol-difficulty artifact, not proof that neural sequence models are categorically that much more accurate at the same underlying task. Any thesis claim of the form "Model X beats Model Y" that crosses this family boundary needs this caveat attached — or, better, the classical/hybrid models should be re-evaluated in the same walk-forward one-step manner (feed real history, predict one step, slide forward) for a truly fair head-to-head. Nobody has done that yet in this repo.

## 2. Stale artifacts in `models/` — different target-column name, different dataset

The `models/` folder contains saved model files (`lstm_2min.keras`, `gru_2min.keras`, `transformer_2min_state_dict.pth`) and CSV metrics (`{lstm,gru,transformer}_{summary,fold_metrics}_2min.csv`) that are **not** from the same run as the current `final_lstm.ipynb`/`final_gru.ipynb`/`train.ipynb` notebooks:

- The saved scaler/meta `.npz` files store `target_column = 'T.F. Heater Serpentine Coil Inlet Temperature'` (**no "Average" prefix**) — the older column-naming convention. Every current notebook uses `'Average T.F. Heater Serpentine Coil Inlet Temperature'`.
- The saved fold-metrics CSVs show `block_size = 1118` (development = 6708 rows) — this matches `data/sampling/sampled_2min.csv` (8388 rows total), **not** `data/final_df_002.csv` (5760 rows, block_size = 768) that every current notebook actually loads.
- **Concretely: don't trust `models/*.csv` as "the latest LSTM/GRU/Transformer numbers."** The authoritative latest numbers are the ones embedded in each notebook's own executed cell outputs, transcribed into `results.md`.
- `second_experiment_interval_eval.ipynb` (root) knowingly loads these stale artifacts to test generalization to coarser sampling intervals — that's a legitimate, intentional use of them (it's testing the *older* trained models, not claiming to represent current results). Just don't confuse its baseline row with the current pipeline's numbers.

## 3. DLinear/NBeats folders mix vendored reference code with the actual thesis notebook

Both `DLinear/` and `NBeats/` were added by pulling in the original authors' repositories wholesale:

- `DLinear/`: `models/`, `exp/`, `data_provider/`, `utils/`, `scripts/`, `run_longExp.py`, `run_stat.py`, `weight_plot.py`, `requirements.txt`, `README.md` are the **vendored cure-lab repo** — kept only as an architecture reference. `weight_plot.py`/`run_longExp.py` etc. are **not runnable as part of this thesis pipeline** (they expect the original repo's benchmark dataset layout under `./dataset`, which doesn't exist here).
- `NBeats/`: `common/`, `models/`, `experiments/` (with `.gin` configs) are the **vendored ElementAI repo** (CC BY-NC 4.0 licensed) — same story; its `gin`-configured `trainer()`, M3/M4/Tourism/Electricity/Traffic `main.py` scripts, and MAPE/MASE/SMAPE losses are not used by the thesis notebook.
- In both cases, the actual thesis experiment is **only** `notebooks/final_{dlinear,nbeats}.ipynb`, which **re-implements the model classes inline** (simplified for a single univariate channel) rather than importing/calling into the vendored code. Don't assume changes to the vendored `models/*.py` files will affect the notebook, or vice versa — they're disconnected.
- `DLinear/EXPERIMENT.md` documents the thesis experiment (kept separate from `DLinear/README.md`, which is the vendored repo's own README). `NBeats/README.md` documents the thesis experiment directly (no vendored README existed there to conflict with) — so despite the different filenames, both play the same "thesis experiment documentation" role as `lstm-gru-models/README.md`, `transformer-models/README.md`, `hybrid-models/README.md`.

## 4. DLinear/N-BEATS have not been executed at full scale

Both `final_dlinear.ipynb` and `final_nbeats.ipynb` were built and validated with **reduced-scale smoke tests** (a handful of epochs, and for N-BEATS also a reduced stack count) run against the real `final_df_002.csv` data, confirming correct shapes/training/metrics — but neither has been run at its actual configured training budget (DLinear: `epochs=200`; N-BEATS: `stacks=30, epochs=200`). **There are no real fold/summary metrics for these two models yet.** Do not fabricate or assume numbers for them — check `results.md`'s pending section, or re-run the notebooks, before citing DLinear/N-BEATS results.

N-BEATS in particular, at the user-chosen paper-default config (~26.6M parameters), is estimated (by scaling up the smoke test's wall-clock time) to take on the order of **hours on CPU** for the full 5-fold CV + final fit — a GPU Colab runtime is strongly recommended before attempting a full run.

## 5. Save-path conventions are inconsistent across notebooks

- `lstm-gru-models`/`transformer-models` commented-out save cells target `../../models/` (repo-root `models/` folder), with `{model}_summary_2min.csv` / `{model}_fold_metrics_2min.csv` naming.
- `DLinear`/`NBeats` notebooks (added this session) follow that same `../../models/` local convention for consistency with LSTM/GRU.
- The statistical-model notebooks save to **Colab Drive folders** (`drive/MyDrive/{AR,ARIMA,Moving_Average,SARIMA}/...`) — except SARIMA, whose actual executed run used a **local relative path** (`../../data/SARIMA/`), which is why `data/SARIMA/` is the one statistical-model output folder that actually exists in this repo.
- `summary.ipynb` (root) expects yet another Drive convention: `drive/MyDrive/<Model>/summary_metrics.csv` for **every** model including LSTM/GRU/Transformer/Hybrid.
- **Net effect:** there is no single save location every notebook agrees on. If you want `summary.ipynb` to actually produce a populated comparison chart, you need to either standardize save paths first or edit its `MODEL_SUMMARY_PATHS` dict to match wherever things really got saved.

## 6. Root-level files that were deleted (uncommitted) at last check

`git status` showed these tracked files removed from the working tree but not committed (as of the last time this was checked — re-run `git status` to confirm current state before assuming this is still true):
- `interval_eval_clustered_bars_ieee.png` (untracked-deletion)
- `interval_eval_metrics.csv` (staged deletion)
- `output.png` (untracked-deletion)

These are outputs of `second_experiment_interval_eval.ipynb`. If you need them, either recover from git history (`git checkout -- <path>` after confirming with the user, since this discards a working-tree change) or regenerate by re-running that notebook.

## 7. Miscellaneous smaller notes

- `transformer-models/README.md` says `epochs = 10 ("can be increased")` — **stale**; the actual executed `train.ipynb` used `epochs = 200`, confirmed from its own cell output. Trust cell outputs over READMEs when they disagree.
- The Hybrid model's fold-5 validation MSE outlier (3572.9) is not root-caused in the notebook — worth investigating if the Hybrid model is going to be taken seriously in the final comparison (likely candidates: the 768-step recursive LSTM forecast diverging for that fold's specific training window, or a poor ARIMA order pick for the residuals of that fold).
- `eda/data_cleaning.ipynb`, `data_processing.ipynb`, `feature_selection.ipynb` have no markdown documentation inside (code-only) — they're presumed to be what produced `final_df_001.csv` → `final_df_002.csv`, but weren't traced cell-by-cell in this write-up. If you need to know exactly how a specific `final_df_002.csv` column was engineered, read these notebooks directly.
