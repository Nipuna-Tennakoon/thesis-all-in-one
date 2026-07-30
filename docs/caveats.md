# Caveats, Gotchas, and Open Items

Read this before citing numbers, re-running comparisons, or trusting a saved artifact at face value.

## 1. Two incompatible test-time evaluation regimes (the single most important caveat)

Every model shares the same 80/20 chronological split and the same 6-block/5-fold expanding-window CV — but **how the untouched test set is actually fed to the model at inference time differs by model family**, and this is the primary driver of the large test-MSE gap in `results.md`, not just "model quality":

- **Windowed / teacher-forced family** — LSTM, GRU, Transformer, DLinear, N-BEATS, PatchTST, TimeMixer. The test set is turned into sliding windows built directly from the **real** historical values, every time. At every test point the model sees the true recent history and predicts exactly one step ahead. This is walk-forward one-step-ahead evaluation — the easier task.
- **Recursive / iterated family** — AR, MA, ARIMA, SARIMA, and the Hybrid LSTM+ARIMA. The model is fit once at the end of the development set, then asked to forecast the **entire** untouched-test horizon (1152 steps) in a single shot (`.forecast(steps=1152)` for the statsmodels-based models; step-by-step self-feeding for Hybrid's LSTM leg). No real intermediate values are ever given back — errors compound over the full horizon. This is a strictly harder task.

**Implication:** the ~4.5–12× gap between "windowed" test MSE (≈2.33–2.59) and "recursive" test MSE (≈11.6–28.8) is largely a protocol-difficulty artifact, not proof that neural sequence models are categorically that much more accurate at the same underlying task. Any thesis claim of the form "Model X beats Model Y" that crosses this family boundary needs this caveat attached — or, better, the classical/hybrid models should be re-evaluated in the same walk-forward one-step manner (feed real history, predict one step, slide forward) for a truly fair head-to-head. Nobody has done that yet in this repo.

## 2. Stale artifacts in `models/` — different target-column name, different dataset

The `models/` folder contains saved model files (`lstm_2min.keras`, `gru_2min.keras`, `transformer_2min_state_dict.pth`) and CSV metrics (`{lstm,gru,transformer}_{summary,fold_metrics}_2min.csv`) that are **not** from the same run as the current `final_lstm.ipynb`/`final_gru.ipynb`/`train.ipynb` notebooks:

- The saved scaler/meta `.npz` files store `target_column = 'T.F. Heater Serpentine Coil Inlet Temperature'` (**no "Average" prefix**) — the older column-naming convention. Every current notebook uses `'Average T.F. Heater Serpentine Coil Inlet Temperature'`.
- The saved fold-metrics CSVs show `block_size = 1118` (development = 6708 rows) — this matches `data/sampling/sampled_2min.csv` (8388 rows total), **not** `data/final_df_002.csv` (5760 rows, block_size = 768) that every current notebook actually loads.
- It is not just a different resampling of the same window: `sampled_2min.csv` starts at **`2024-06-22 00:00:00`**, whereas `final_df_002.csv` covers **`2024-08-01 06:40:00` → `2024-09-10 06:30:00`**. Different date range, different cadence, different column name — a genuinely different dataset.
- **Concretely: don't trust `models/*.csv` as "the latest LSTM/GRU/Transformer numbers."** The authoritative latest numbers are the ones embedded in each notebook's own executed cell outputs, transcribed into `results.md`.

### 2a. The `2min` in filenames is misleading

`final_df_002.csv` — what every current notebook trains on — is sampled at **10-minute** intervals (verified: median `Date Time` delta = `0 days 00:10:00`). But the `models/` artifacts are all named `*_2min.*`, and the commented-out save cells inside the DLinear, N-BEATS, and PatchTST notebooks copy that same `_2min` suffix.

So a file named `patchtst_summary_2min.csv` would actually contain results from **10-minute** data. The suffix is inherited convention from the older 2-minute pipeline, not a description of the data. If those save cells are ever uncommented, renaming to `_10min` (or dropping the suffix) would prevent a real mix-up later.
- `second_experiment_interval_eval.ipynb` (root) knowingly loads these stale artifacts to test generalization to coarser sampling intervals — that's a legitimate, intentional use of them (it's testing the *older* trained models, not claiming to represent current results). Just don't confuse its baseline row with the current pipeline's numbers.

## 3. DLinear/NBeats/PatchTST/TimeMixer folders mix vendored reference code with the actual thesis notebook

All four of `DLinear/`, `NBeats/`, `PatchTST/`, and `TimeMixer/` were added by pulling in the original authors' repositories wholesale:

- `DLinear/`: `models/`, `exp/`, `data_provider/`, `utils/`, `scripts/`, `run_longExp.py`, `run_stat.py`, `weight_plot.py`, `requirements.txt`, `README.md` are the **vendored cure-lab repo** — kept only as an architecture reference. `weight_plot.py`/`run_longExp.py` etc. are **not runnable as part of this thesis pipeline** (they expect the original repo's benchmark dataset layout under `./dataset`, which doesn't exist here).
- `NBeats/`: `common/`, `models/`, `experiments/` (with `.gin` configs) are the **vendored ElementAI repo** (CC BY-NC 4.0 licensed) — same story; its `gin`-configured `trainer()`, M3/M4/Tourism/Electricity/Traffic `main.py` scripts, and MAPE/MASE/SMAPE losses are not used by the thesis notebook.
- `PatchTST/`: `layers/`, `models/`, `exp/`, `data_provider/`, `utils/`, `scripts/`, `run_longExp.py` **and the entire `Formers/` subtree** (a nested vendored FEDformer + Pyraformer, plus Autoformer/Informer/Transformer shell scripts) are the **vendored PatchTST repo** — reference only. Note `Formers/Pyraformer/pyraformer/lib/lib_hierarchical_mm_float32_cuda.so` is a checked-in compiled CUDA binary that nothing in this thesis uses.
- In all four cases, the actual thesis experiment is **only** `notebooks/final_{dlinear,nbeats,patchtst,timemixer}.ipynb`, which **re-implements the model classes inline** (simplified for a single univariate channel) rather than importing/calling into the vendored code. Don't assume changes to the vendored `models/*.py` or `layers/*.py` files will affect the notebooks, or vice versa — they're disconnected.
- `DLinear/EXPERIMENT.md`, `PatchTST/EXPERIMENT.md` and `TimeMixer/EXPERIMENT.md` document their thesis experiments (kept separate from the vendored repos' own READMEs). `NBeats/README.md` documents its thesis experiment directly (no vendored README existed there to conflict with) — so despite the different filenames, all three play the same "thesis experiment documentation" role as `lstm-gru-models/README.md`, `transformer-models/README.md`, `hybrid-models/README.md`.

### 3a. Latent bug inherited from the vendored PatchTST code

`PatchTST/layers/PatchTST_layers.py`'s `Coord2dPosEncoding` calls `pv(...)`, which **is never defined anywhere in the repo**. Using `pe='lin2d'` or `pe='exp2d'` with the vendored code raises `NameError`. The thesis notebook defines a small `pv` so all 11 `pe` options work; the vendored file is left untouched. If anyone later switches the notebook to import from `layers/` instead of its inline copy, this bug comes back.

## 4. TimeMixer has not been executed at full scale

`final_timemixer.ipynb` is built and validated against the real `final_df_002.csv` — a 3-epoch run of the complete pipeline (5-fold CV, final fit, every figure) finished in ~93 s on CPU and already reached test MSE 2.67 with no train/test gap. All optional hyperparameter paths were separately smoke-verified (both `decomp_method` options, all three `down_sampling_method` options, six `down_sampling_layers`/`window` combinations, `channel_independence=0`, `use_norm=0`, `e_layers=1`, alternative `moving_avg`/`d_model`/`d_ff`, early stopping + best-weight restore, and all four assertion guards firing). But it has **not** been run at its configured `epochs=200`, so **there are no real fold/summary metrics for TimeMixer yet.** Do not fabricate or assume numbers — check `results.md`, or run the notebook.

At ~58k parameters the full run extrapolates to roughly 1.5–2 h on CPU (much less on GPU).

### 4b. PatchTST has now run — and came out worst of the windowed family

Superseding an earlier note here: PatchTST **has** been executed, unmodified at its shipped defaults, and needed no retune (train 2.8548 vs test 2.5899 — consistent). But its test MSE (2.5899) is the **worst** of the windowed family despite having the **best** CV train MSE (2.7862). The CV-to-test ranking inverts. Treat this as evidence that the windowed family is not genuinely separated on this dataset rather than as a defect in PatchTST — see `results.md`.

### 4a. Paper-default capacities are wrong for this dataset

N-BEATS was first run at its paper-default generic size (30 stacks × 4 layers × 512 units, ~26.6M parameters, `seq_len=96`) and **overfit hard**: train MSE ≈ 0.26 against test MSE ≈ 3.10. It only became competitive after being cut to `stacks=2, layers=1, layer_size=128, seq_len=10` with `dropout=0.25` added by hand (the vendored N-BEATS has no dropout anywhere).

Generalize this before adding the next architecture from the long-horizon-forecasting literature: those defaults are tuned for large multivariate benchmarks (ETT/electricity/traffic, hundreds of thousands of rows, 96–720-step horizons). This dataset is 5760 rows, univariate, one-step-ahead. **Start small, add regularization, and check the train/validation gap early.** PatchTST's defaults happen to already be small (`d_model=16` → ~16.8k params) plus `dropout=0.3` and RevIN, which is why they were kept as-is.

## 5. Save-path conventions are inconsistent across notebooks

- `lstm-gru-models`/`transformer-models` commented-out save cells target `../../models/` (repo-root `models/` folder), with `{model}_summary_2min.csv` / `{model}_fold_metrics_2min.csv` naming.
- `DLinear`/`NBeats`/`PatchTST`/`TimeMixer` notebooks follow that same `../../models/` local convention (TimeMixer's uses a `_10min` suffix instead of the misleading `_2min`) for consistency with LSTM/GRU — all still commented out, and all carrying the misleading `_2min` suffix described in §2a.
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
