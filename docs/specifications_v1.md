<!-- COPY of the frozen master spec. Do not edit here.
Master: <thesis folder>/experiments/specifications_v1.md (approved 2026-11-29).
Master SHA-256: 20202e09f781c539aa55a93931240d0e4d3fee5309c7130ab1c8d97b4b5f9608
Everything below this comment is byte-identical to the master. Changes go into a new specifications_v2.md in the thesis folder first, then are copied here. -->

# Experiment specification v1: multi-step evaluation (Study A) and sampling study (Study B)

| | |
|---|---|
| **Status** | **APPROVED by the user 2026-11-29. Frozen (G3):** later changes go into `specifications_v2.md`. The pre-freeze check of 2026-11-29 (§17b) added rule ME7, confirmed by the user the same day. Repo code changes start only when the user says so (G2). |
| **Governs** | Every code change for the next round of experiments in `../Repos/thesis-all-in-one` (GitHub `thesis-all-in-one`). |
| **Linked** | `decisions/ADR-003-literature-applications-and-baselines.md`; `results/experiment_results.md` (current numbers); `results/model_specifications.md` (as-run settings); `experiments/research_heater_response_time.md` (horizon evidence) |
| **Decides** | The user decides. Claude proposes and records the answers in §15. |

**Status labels used on every rule**
- `FIXED`: decided by the user (with the date). The code must follow it.
- `PROPOSED`: Claude's recommendation. Approved with the file on 2026-11-29 and binding for the code.
- `OPEN`: needs the user's answer first (decision ID given).

---

## G. Governance
- **G1** `FIXED` (user 2026-11-28): this file is the single source for the next experiment code. Code that disagrees with it is a bug.
- **G2** `FIXED` (user 2026-11-28): no code in the repo changes until the user approves this file and says to start.
- **G3** `PROPOSED`: once approved, this file is frozen. Later changes go into `specifications_v2.md` with a change log.
- **G4** `PROPOSED`: code cites the rule it implements in a comment (e.g. `# spec FT3`).
- **G5** `FIXED` (CLAUDE.md): new numbers reach the thesis only through `results/experiment_results.md`, traced to an executed notebook.

## 0. Purpose and research questions
- **R0.1** `FIXED` (user 2026-11-28, ADR-003 D1 = a): statistical models get the same information as the deep-learning models. At each forecast origin every model sees the observed values up to that origin. A forecast made at an earlier origin is never carried forward as an input. Within one 6-step forecast, how the later steps are produced depends on the model (FT13).
- **R0.2** `FIXED` (user 2026-11-28): Study A goes from one step ahead to several steps ahead.
- **R0.3** `FIXED` (user 2026-11-28, D7): the forecast horizon is **60 minutes**, i.e. 6 steps of 10 min (§16).
- **R0.4** `PROPOSED` research questions:
  - **RQ-A (Objective 2):** how does the error of statistical, deep-learning and foundation models grow from 10 to 60 minutes ahead compared with persistence, and from which lead time (if any) does a more complex model give a significant gain?
  - **RQ-B (Objective 3):** unchanged from the current thesis (§10).
- **R0.5** `PROPOSED` out of scope for this round (journal paper): multivariate inputs, probabilistic forecasts, hyperparameter search, a fixed-lead sampling study.
- **R0.6** `FIXED` (user 2026-11-28, D9): the look-back is **12 hours** (72 steps) for every trained model and foundation model in Study A.

## 1. Notation
| Symbol | Meaning |
|---|---|
| y_i | target value at row i (0-based), °C |
| t | forecast origin: the row of the last observed value a forecast may use |
| L | look-back (number of input steps): inputs y_{t−L+1} … y_t |
| h | horizon step, 1 … H; forecast ŷ_{t+h\|t}; lead time = 10·h min in Study A |
| H | largest horizon step (Study A: 6) |
| Study A | model comparison on the 10-min data (Objective 2), **rebuilt** in this round |
| Study B | sampling-interval study on the 2-min data (Objective 3), **unchanged** |

## 2. Data
- **DA1** `FIXED`: Study A uses `data/final_df_002.csv`, column `Average T.F. Heater Serpentine Coil Inlet Temperature`.
  - 5,760 rows at 10 min, 2024-08-01 06:40 → 2024-09-10 06:30 (40 days).
  - Checked 2026-11-28: no missing values, every step exactly 10 min.
  - The file was produced by `eda/data_cleaning.ipynb` from `final_df_001.csv` and is not changed in this round.
- **DA2** `FIXED`: Study B uses the existing split files in `data/sampling/` (`2min_train.csv`, `2min_val.csv`, `{2,4,6,8,10}min_test.csv`), column `T.F. Heater Serpentine Coil Inlet Temperature`, 12 days at 2 min.
- **DA3** n/a this round: Study B is unchanged. The 2-min series has one duplicate timestamp (2024-06-26 00:00) and one missing reading (2024-07-01 09:10). They do not affect the existing results and are recorded for the journal paper.
- **DA4** `PROPOSED`: no `fillna(0)` in new or rewritten code. Assert instead that the target has no missing values. Every notebook has it today; there are no missing values, so it had no effect on the old numbers.
- **DA5** `FIXED`: univariate. The only input is the history of the target.
- **DA6** `FIXED` (ADR-002 A5): in the text the target is the "serpentine coil inlet temperature".
- **DA7** `FIXED` (user 2026-11-28): both series are the **average** of the two coil inlet sensors.

## 2b. Data loading (all notebooks)
- **DL1** `FIXED` (user 2026-11-28): every notebook reads its data from the **local repo `data/` folder first**. Only if the file is not there does it look in **Google Drive**.
- **DL2** `PROPOSED`: one shared helper, `common/paths.py: find_data_file(relative_path)`, used by every notebook:
  1. **Local:** find the repo root by walking up from the working directory to the first folder that contains `data/`. This works for notebooks in `<model>/notebooks/`, the repo root and a Colab clone at `/content/thesis-all-in-one`. Return `<root>/data/<relative_path>` if it exists.
  2. **Drive** (only if step 1 fails):
     - Mount Drive at this point, never at notebook start. In Colab the root is `/content/drive/MyDrive`; elsewhere it is the folder in the environment variable `THESIS_DRIVE_ROOT` (e.g. Google Drive for desktop).
     - Look first in the current folder, `MSC Research Thesis/<relative_path>`.
     - Then search the whole Drive for the file name.
     - Exactly one match is accepted. Zero matches or several matches stop the notebook, with an error that lists what was found.
  3. Print the path used and where it came from (local or Drive).
- **DL3** `PROPOSED`: integrity check. After loading, compute the file's SHA-256 and compare it with the table below. Stop on a mismatch, because a Drive copy may differ from the repo copy. Path, source and hash go into the run manifest (RP3).

  | File | SHA-256 (repo copy, 2026-11-28) |
  |---|---|
  | `data/final_df_002.csv` | `5a1cd0d6601eb7306db7c4dbe6ffe769a0008c2b5203f952b7be342a5cc0eacb` |
  | `data/sampling/2min_train.csv` | `1121516ea4e538a3dd76a30eb4f4152697a8904303df3987705f92d76db0a1f3` |
  | `data/sampling/2min_val.csv` | `ec25b366fa3722f77dbe54cf6ff9b401c5a55857c2d51de045d107238a07139e` |
  | `data/sampling/2min_test.csv` | `17a7590696e8d5c2628c0decf35aa39b13676d12731c0d9e5f410de12db24625` |
  | `data/sampling/4min_test.csv` | `196815a808c1ab4e113aa82a5996c5f2c303f72517fd0dcdc6b002fd26dbd03c` |
  | `data/sampling/6min_test.csv` | `5af7301c264c26be2e0a19fce9bd8a5ea5a7bc590efa6e400eb0ff96bd9fbfb0` |
  | `data/sampling/8min_test.csv` | `79af822b36b49b4d4aab28f5790274661955fd51c729138e0c6b81bf62873061` |
  | `data/sampling/10min_test.csv` | `450aa76b6147f42c6169a71170b79a31ca5c3daaaad6e4aa57653d9d9896449c` |

  Files not in the repo (the EDA raw files) have no fixed hash; their hash is printed and logged.
- **DL4** `PROPOSED`: code bootstrap.
  - The first code cell of every notebook finds the repo root, by the same walk-up as DL2 plus `/content/thesis-all-in-one`, and adds it to `sys.path` so `common/` can be imported.
  - In Colab the repo is cloned first. The data in `data/` is tracked in git, so a clone already has it locally. A private repo needs a GitHub token kept in Colab secrets, never typed into the notebook.
- **DL5** `PROPOSED`: scope.
  - **All notebooks get the DL2 loader:** Study A (rewritten), Study B sampling notebooks, `eda/*`, `transformer-models/notebooks/main.ipynb`, `plot_test_metrics.ipynb`.
  - **Notebooks re-executed in this round:** Study A, the new Study B persistence notebook and `transformer_sampling.ipynb` (D21).
  - **Notebooks not re-executed:** the Study B sampling notebooks (refactored to `config.yml`, SS0b) and the EDA notebooks (loader cell only). Their saved outputs stay the record, and a note at the top records the change.

    Re-running them would change Tables 6.3/6.4, because five of the nine sampling notebooks set no random seed (§17 RV6). Exception: `transformer_sampling.ipynb` is re-executed (D21 = b).
  - **Two current paths to replace:**
    - `transformer-models/notebooks/main.ipynb` reads from `/home/pasindu/…`, a path on another computer. It is a legacy notebook, not used for any thesis number.
    - The EDA notebooks read `../dataset/…`, a folder that is not in the repo. Their raw files are then found through the Drive search.
- **DL6** `PROPOSED`: outputs are written under `<repo>/results/` (RP1). In Colab the clone is temporary, so each notebook also copies its outputs to `MyDrive/MSC Research Thesis/results/` at the end, and the results are committed to the repo afterwards. No new outputs are written into the Drive `sampling/` data folder (the sampling notebooks do that today).
  - PNG and PDF files are git-ignored (`.gitignore`), so the figures are kept through the Drive copy, not through git.
  - The final figures that go into the thesis are also copied to the thesis `charts/` folder at the text update.

## 2c. Configuration file
- **CF1** `FIXED` (user 2026-11-29): every parameter and path lives in **one file, `config.yml`, at the repo root**. To retrain with other settings, only this file is edited, never the notebooks.
- **CF2** `PROPOSED`: `config.yml` holds:
  - **paths:**
    - the local data folder and the file names (`final_df_002.csv`, `sampling/*`);
    - the Drive folder name (`MSC Research Thesis`) and the `THESIS_DRIVE_ROOT` fallback (DL2);
    - the results, figures and models folders (DL6, FG1, MO1);
    - the expected SHA-256 values (DL3);
  - **data:** target column names (DA1, DA2);
  - **study settings:**
    - Study A splits: development rows 4,608; 6 blocks of 768; 5 folds;
    - L = 72, H = 6, step = 10 min;
    - training-metric start row 240 (ME6);
    - seed 2021;
  - **one section per model** with every setting in MD7: architecture sizes, learning rate, schedule, gradient clipping, batch size, epochs, dropout, and the statistical orders (MD3, MD5);
  - **foundation models:** model IDs, context 72, point forecast (mean/median), TimesFM frequency ID 0;
  - **scoring:** reported horizons (h = 1 and 6), DM settings, Holm α = 0.05, the list of models in the tests (ST1, ST3).
- **CF3** `PROPOSED`: notebooks contain **no hard-coded parameters or paths**.
  - They read everything through `common/config.py` (`load_config()`), which checks that every required key is present and stops with a clear message if one is missing or misspelled.
  - A notebook may only select its own model section, e.g. `cfg.models.lstm`.
- **CF4** `PROPOSED`: the values in `config.yml` for the thesis runs are exactly the values in this spec.
  - Changing a value for a thesis run is a spec change (G3: `specifications_v2.md`).
  - Exploratory runs use a copy (e.g. `config_trial.yml`, passed by name) and write to a separate results folder, so they can never be mixed with thesis results.
- **CF5** `PROPOSED`: each run saves a copy of the config it used, plus its SHA-256, in its manifest (RP3). Any number can then be traced to the exact settings.
- **CF6** `PROPOSED`: scope.
  - Study A notebooks, the two analysis notebooks (PL1, PL2) and the Study B persistence notebook use `config.yml`.
  - The Study B sampling notebooks also take **all** their settings and paths from it (section `study_b`, as-run values; SS0b), so a later retrain needs only a config edit.
  - The EDA notebooks only take their paths from it.
  - `pyyaml` is added to `requirements.txt` (RP7).

## 3. Splits

### Study A (10 min)
- **SP1** `FIXED` (unchanged): development = rows 0–4,607 (32 days, to 2024-09-02 06:30). Test = rows 4,608–5,759 (1,152 rows, 8 days, from 2024-09-02 06:40). The test set is never used for any choice.
- **SP2** `FIXED` (unchanged): six development blocks of 768 rows (5 d 8 h each). Block b = rows 768(b−1) … 768b−1.

  | Block | Start |
  |---|---|
  | B1 | 08-01 06:40 |
  | B2 | 08-06 14:40 |
  | B3 | 08-11 22:40 |
  | B4 | 08-17 06:40 |
  | B5 | 08-22 14:40 |
  | B6 | 08-27 22:40 |
- **SP3** `FIXED` (unchanged): expanding-window CV with 5 folds. Fold k trains on B1 … Bk (rows 0 … 768k−1) and validates on B(k+1).
- **SP4** `FIXED` (unchanged): the final model of each type is trained on all development rows and scored once on the test set.
- **SP6** `PROPOSED`: every model splits the **raw rows** first and builds windows afterwards (FT2–FT5). Today LSTM and GRU build input–target pairs first and split the pairs. That moves their development/test boundary by one row: row 4,608 becomes a development target and only 1,151 test rows are scored (§17 RV3).

### Study B (2 min)
- **SP5** `FIXED` (unchanged): train 2024-06-22 00:00 → 06-28 23:42 (5,032 rows), validation → 06-30 03:38 (838), test 06-30 03:40 → 07-03 15:32 (2,517). The coarser test sets take every k-th row of the 2-min test segment.

## 4. Forecast task: how the window moves (Study A)

### 4.0 What stays and what changes
| Item | Now (one step) | Next (6 steps) |
|---|---|---|
| Blocks, folds, final model, test set | SP1–SP4 | **unchanged** |
| One training sample | L inputs → 1 target | 72 inputs → 6 targets (FT5, FT6) |
| Last training sample | target = last training row | all 6 targets inside the training rows (FT5) |
| Validation and test | windows built inside each block, so models with different L are scored on different rows | origin slides 1 row at a time from the row **before** the block; every model is scored on the same origins (FT1–FT4) |
| Statistical models | fitted, then one recursive forecast over the whole block (768 / 1,152 steps) | state updated with the observed values at each origin, then 6 steps (FT8) |
| Scores | one number per block | one number per horizon step h (ME1) |
| Scaler | fitted on the whole series, test set included | fitted on the training rows only (PP1) |

### 4.1 Rules
- **FT1** `PROPOSED`: rolling origin. In every validation block and in the test set, the origin t moves forward one row at a time. At each origin each model forecasts ŷ_{t+1|t} … ŷ_{t+H|t} from y_0 … y_t only. No model is retrained inside a block.
- **FT2** `PROPOSED`: inputs may reach back before the block, into the training rows (or the development rows for the test set). These are past observations, so this is not leakage.
- **FT3** `PROPOSED`: every target lies inside the block. For a block s … e the origins are t = s−1 … e−H.
- **FT4** `PROPOSED`: one common origin set (FT3) for every model and every h. This replaces today's situation, where the number of scored rows depends on the look-back:

  | Look-back today | Validation rows per block | Test rows |
  |---|---|---|
  | 1 step (LSTM/GRU) | 768 | 1,151 (SP6) |
  | 10 steps | 758 | 1,142 |
  | 96 steps (DLinear, TimesFM, Chronos) | 672 | 1,056 |
- **FT5** `PROPOSED`: training samples come from the training rows only. Origins run t = L−1 … n_train−1−H, giving n_train − L − H + 1 samples. No validation value is ever a training target.
- **FT6** `PROPOSED`: direct multi-output.
  - Each trained model has H outputs and is trained once per fold.
  - The loss is the MSE averaged equally over the H outputs (scaled values).
- **FT7** `FIXED` (ADR-003 D1 = a): persistence, ŷ_{t+h|t} = y_t for every h.
- **FT8** `PROPOSED`: statistical models.
  - Parameters are estimated once per fold on the training rows, and once on the development rows for the test.
  - They are then run over the block with these fixed parameters (`apply`/`append`, `refit=False`). The 6-step forecast at origin t is the model's conditional mean given y_0 … y_t.
  - ARIMA and SARIMA forecasts are computed from the filtered state at t: one filter pass, then 6 steps of the state equation. Checked 2026-11-28: identical to `append` + `forecast(6)` (difference 0.0), and fast enough for SARIMA's large state.
  - AR(5): use the `AutoReg` coefficients and run the AR recursion on the observed lags.
  - MA (window 4): ŷ_{t+h|t} = mean(y_{t−3} … y_t) for every h.
- **FT9** `FIXED` (user 2026-11-28, D12): foundation models run zero-shot with a context of the **72 steps** up to t, and forecast 6 steps.
  - The point forecast stays as run: TimesFM = mean, Chronos-Bolt = median.
  - TimesFM pads the 72-step context to its 32-step patch grid internally; accepted.
- **FT10** `FIXED` (user 2026-11-28): **H = 6** (10 … 60 min, every step reported) and **L = 72** (12 h). This gives:
  - 763 origins per validation block and 1,147 on the test set (origins 4,607 … 5,753);
  - training samples: 768k − 77 in fold k (691 in fold 1, 3,763 in fold 5) and 4,531 for the final model.
- **FT11** `PROPOSED`: the h = 1 results replace the current one-step results (Tables 6.1/6.2, Figs 6.7–6.11). The old numbers stay in `results/experiment_results.md` as history.
- **FT12** `PROPOSED`: h = 1 is scored on the common origins (1,147 on the test set), not on all 1,152 test rows. Small differences from a pure one-step run are therefore expected; for example, persistence gives 2.5055 on 1,147 origins against 2.4946 on 1,152. The thesis states the origin counts.

- **FT13** For information: how each model produces the 6 steps from one origin (follows from FT6–FT9, MD5, D20).

  | Model | How the 6 steps are produced |
  |---|---|
  | LSTM, GRU, N-BEATS, DLinear, PatchTST, TimeMixer, AUNet | **direct**: one pass, 6 outputs, no forecast fed back |
  | Transformer | direct (D20 = a) |
  | TimesFM, Chronos | direct: the pretrained model outputs a multi-step block in one pass |
  | AR, ARIMA, SARIMA | **recursive by definition**: step h uses the forecasts of steps 1 … h−1 in place of the unknown future readings (the conditional mean) |
  | Hybrid | LSTM part direct, residual-ARIMA part recursive (MD5) |
  | Persistence, MA | flat: the same value for all 6 steps |

### 4.2 Picture (fold 1, example L = 4, H = 3)
```
          training rows (B1: 0–767)   |  validation block B2 (768–1535)
row:      …  764  765  766  767       |  768  769  770  771  …  1533 1534 1535
t = 767:      ■    ■    ■    ■        |   1    2    3
t = 768:           ■    ■    ■        |   ■    1    2    3
t = 769:                ■    ■        |   ■    ■    1    2    3
  …
t = 1532:                                       ■    ■    ■    ■    1    2    3
■ = observed input (never a forecast)     1 2 3 = forecast steps h
```

## 5. Pre-processing (Study A)
- **PP1** `PROPOSED`: min-max scaling to [0, 1], fitted on the training rows only (the fold's training rows; the development rows for the final model). It is applied unchanged to later rows, and forecasts are converted back to °C before scoring.
  - Today: LSTM, GRU, DLinear, N-BEATS, PatchTST and TimeMixer fit on the whole series, test set included.
  - Hybrid and AUNet already fit on the training rows.
- **PP2** `FIXED` (user 2026-11-28, D18): the same scaling for every trained model; the Transformer's cumulative log-return input is dropped. This also removes a scale mismatch in the current Transformer code, where training inputs are multiplied by 2 and validation/test inputs are not (§17 RV4). The RevIN layers inside PatchTST and TimeMixer stay as part of the architecture.
- **PP3** `PROPOSED`: persistence, MA, AR, ARIMA, SARIMA and the foundation models use the raw °C values.

## 6. Models
- **MD1** `FIXED` (user 2026-11-28, D8): every model is kept.
  - **Study A (16):**
    - baseline: persistence;
    - statistical: MA, AR, ARIMA(1,0,5), SARIMA(1,0,5)(1,1,1)₁₂₀;
    - deep learning: LSTM, GRU, Hybrid ARIMA-LSTM, Transformer, N-BEATS, DLinear, PatchTST, TimeMixer, AUNet;
    - foundation: TimesFM, Chronos.
  - **Study B:** unchanged (nine trained models) plus the persistence row (SS1).
- **MD2** `PROPOSED`: keep the as-run architectures and optimiser settings (MD7). Only the input length (72), the output size (6) and the items in MD8 change. There is no new hyperparameter search.
- **MD3** `PROPOSED`: statistical orders stay: AR lag 5, MA window 4, ARIMA(1,0,5) with constant, SARIMA(1,0,5)(1,1,1)₁₂₀ with `enforce_stationarity=False` and `enforce_invertibility=False`.
- **MD5** `FIXED` (user 2026-11-28, D19 = a): Hybrid.
  - The base LSTM gets 72 inputs and 6 outputs.
  - One residual ARIMA is fitted on the base model's one-step (h = 1) training residuals, in scaled units, chosen by `auto_arima` as now (max p, q = 3; d chosen automatically; non-seasonal; stepwise).
  - At each origin it is updated with the observed one-step residuals up to t (`append`, no refit). It forecasts 6 residual steps, which are added to the 6 LSTM outputs.
  - When `auto_arima` picks d = 0, the correction fades towards zero over the steps. When it picks d = 1 (fold 5 and the final model did last time), the correction levels off instead of fading. Report whichever happens.
- **MD6** `PROPOSED`: SARIMA keeps s = 120 until ADR-003 D3 is answered (Ch 5 must state the true reason). Its fitting and filtering time is logged (TR5).
- **MD7** `PROPOSED` Study A model settings. These are the as-run settings checked in the notebooks on 2026-11-28; the right-hand column is the only change.

  Common to all trained models:
  - MSE loss;
  - Adam optimiser;
  - 200 epochs;
  - unshuffled mini-batches (Keras `shuffle=False`; PyTorch batches taken in order);
  - min-max scaling (PP1).

  | Model | Architecture (as run) | Optimiser settings | Batch | Change for Study A |
  |---|---|---|---|---|
  | LSTM | LSTM(75) → LSTM(30) → LSTM(30) → Dense | lr 1e-3 | 64 | input 72 × 1; Dense(6) |
  | GRU | GRU(75) → GRU(30) → GRU(30) → Dense | lr 1e-3 | 64 | input 72 × 1; Dense(6) |
  | Hybrid | LSTM(50) → Dense(50, ReLU) → Dense(50, ReLU) → Dense + residual ARIMA | lr 1e-3 | 64 | input 72; Dense(6); MD5 |
  | Transformer | encoder only: input value added to a sinusoidal positional encoding (d_model 250), 10 heads, 2 layers, FFN 2048, dropout 0, causal mask, linear output layer | lr 5e-4, StepLR γ 0.95/epoch, grad-clip 0.7 | 64 | min-max input (PP2); Linear(250 → 6) on the last position (MD8) |
  | N-BEATS | generic, 2 blocks × 1 layer × 128, dropout 0.25 | lr 1e-4, grad-clip 1.0 | 64 | backcast 72, forecast 6 |
  | DLinear | moving-average decomposition (kernel 25) + two linear heads | lr 4e-4 | 32 | Linear(72 → 6) × 2 |
  | PatchTST | patch 16, stride 8, 3 layers, d_model 16, 4 heads, d_ff 128, dropout 0.3, RevIN, flatten head | OneCycle, max lr 1e-4 | 64 | seq_len 72 (9 patches), pred_len 6 |
  | TimeMixer | 2 PDM blocks, 3 down-sampling layers (×2), moving average 25, d_model 16, d_ff 32, dropout 0.1 | OneCycle, max lr 0.01 | 64 | seq_len 72 (scales 72/36/18/9), pred_len 6 |
  | AUNet | N-BEATS generic (2 × 1 × 128, dropout 0.25) + attention (4 heads, d 32) | lr 1e-4, grad-clip 1.0 | 64 | backcast 72, forecast 6 |
  | TimesFM 2.0 (500M) | zero-shot, mean point forecast | – | – | context 72, first 6 steps |
  | Chronos-Bolt small | zero-shot, median point forecast | – | – | context 72, prediction length 6 |

  Parameter counts change with the input and output sizes, so Table 5.1 is regenerated from the run manifests (RP3, RP6).
- **MD8** `FIXED` (user 2026-11-29, D20 = a): Transformer output head.
  - Today the network predicts the next value at **every** position of the window, with the loss summed over all positions, and the last position is used as the forecast.
  - **Chosen (a):** a linear head Linear(250 → 6) on the last position gives the 6 outputs, with the loss on those 6 (FT6). The encoder and causal mask stay as they are.
  - Rejected (b): next-value training with recursive steps.

## 7. Training (Study A)
- **TR1** `FIXED` (user 2026-11-28, D13): train for all epochs (200) and keep the final weights. No early stopping. Validation loss may be logged for plots but is never used to choose weights. Overfitting with the 72-step window is reported as found.
- **TR2** `PROPOSED`: batch sizes, optimisers, learning-rate schedules, gradient clipping and unshuffled batches stay as run (MD7). Checked 2026-11-28: they are consistent across the notebooks.
- **TR3** `FIXED` (user 2026-11-28, D17): one training run per model and fit.
  - `PROPOSED`: seed **2021** everywhere, already used by AUNet, PatchTST and TimeMixer. Set the Python, NumPy, PyTorch and TensorFlow seeds again before every fit.
  - Today five of the nine Study A notebooks set no seed.
  - GPU arithmetic can still differ slightly between runs; Ch 7 lists run-to-run variation as a limitation.
- **TR4** `PROPOSED`: fresh initialisation for every fit (as now).
- **TR5** `PROPOSED`: log per fit:
  - training time;
  - inference time per origin;
  - parameter count;
  - hardware;
  - library versions;
  - commit hash;
  - data path and hash.

## 8. Metrics (Study A)
- **ME1** `PROPOSED`: MSE_h (°C²), RMSE_h (°C) and MAE_h (°C) for every model, fold or test set, and h, on the common origins (FT4).
- **ME2** `PROPOSED`: also the mean over h = 1 … 6.
- **ME3** `PROPOSED`: skill against persistence, SS_h = 1 − MSE_h(model) / MSE_h(persistence), in %.
- **ME4** `PROPOSED`: CV summary = mean ± sd over the 5 folds.
- **ME5** `PROPOSED`: headline numbers = test RMSE at 10 min (h = 1) and 60 min (h = 6).
- **ME6** `PROPOSED`: the training error (the "Train" columns of Tables 6.1/6.2) is computed the same way for every model: in-sample rolling origin over the fold's training rows.
  - Origins run t = 239 … n_train−1−H, i.e. the first 240 rows (two seasonal periods) are skipped for every model.
  - Reason: today SARIMA's training MSE (102 ± 85, Table 6.1) is inflated by its seasonal start-up, which an examiner may question.
  - Foundation models have no training error (as now).

- **ME7** `FIXED` (user 2026-11-29): rule for the Objective 2 choice of model, so that Ch 6–8 and the Abstract use one consistent criterion.
  - **Candidates:** the models whose test error at **h = 6 (60 min, the chosen horizon)** is significantly lower than persistence (DM test, Holm, ST1).
  - **Among them, the most accurate model** (lowest test RMSE at h = 6) is the reference.
  - **Any candidate not significantly worse than it** (DM test) counts as equally accurate. Among those, the **simplest** is recommended, judged by trainable parameters and training time (TR5).
  - h = 1 (10 min) is reported alongside, but it does not decide the choice.
  - If no model beats persistence significantly at h = 6, the thesis says so, and that becomes the Objective 2 finding.

## 9. Statistical tests (Study A)
- **ST1** `PROPOSED`: Diebold–Mariano test on the test set at every h.
  - Squared-error loss, two-sided, HAC variance with lag h−1, Harvey–Leybourne–Newbold correction.
  - Comparisons: each model vs persistence; each model vs ARIMA; the best model vs each other.
  - Holm correction within each horizon.
  - The thesis shows h = 1 and h = 6; all h go to the CSV.
  - The two references must be confirmed before citing.
- **ST2** `FIXED` (follows D17): one run per model, so one DM test per pair and horizon.
- **ST3** `FIXED` (user 2026-11-28, D14): the current fold-level tests of `statistical_test.ipynb` (Friedman, Tukey HSD, Holm-corrected Wilcoxon, paired t-tests / Fig 6.9) are kept unchanged in method.
  - They are run on the fold validation MSE at h = 1 and h = 6, for all 16 models (120 pairs per horizon).
  - The inputs are read from `fold_metrics.csv` (MT3), not typed in by hand as today (PL2).

## 10. Study B: sampling-interval study (UNCHANGED)
- **SS0** `FIXED` (user 2026-11-28/29): Study B is a separate study and its **method stays exactly as it is**:
  - trained once on 2-min data;
  - one step ahead;
  - tested on the point-decimated 4, 6, 8 and 10 min test sets;
  - no retraining per interval;
  - RMSE < 1.0 °C criterion, giving 4 min.
- **SS0b** `FIXED` (user 2026-11-29): the **code** of the nine sampling notebooks is refactored so that every parameter and path comes from `config.yml` (section `study_b`) and data loads through the DL2 helper. A future retrain then only needs a config edit.
  - The `study_b` section holds the **as-run** values of each sampling notebook (look-back, architecture, learning rate, epochs, batch, restore-best-weights, seed).
  - The as-run seed is `null` for the five notebooks that set none, and as run for the others.
  - Nothing in the method changes.
- **SS0c** `PROPOSED`: the refactored sampling notebooks are **not re-executed** in this round (except `transformer_sampling.ipynb`, SS5), so Tables 6.3/6.4 keep their numbers.
  - Check after the refactor: the values in `study_b` equal the as-run values in the notebooks and `results/model_specifications.md`.
  - A short smoke run confirms each notebook still runs end to end:
    - 2 epochs, using `config_trial.yml` (CF4);
    - run on a **temporary copy** of the notebook, writing to the trial results folder.

    The original notebook and its saved as-run outputs are never overwritten. (The old executed version of `transformer_sampling.ipynb` stays in git history when it is re-run.)
- **SS1** `FIXED` (user 2026-11-28): a **persistence row** (ŷ(t+1) = y(t) on each decimated test set) is added to Table 6.4 and Fig 6.12 at the next thesis update.
  - It comes from a new, small CPU-only notebook (G5).
  - Expected test MSE: 0.3278 / 0.7516 / 1.0977 / 1.5672 / 2.2016 °C² at 2 / 4 / 6 / 8 / 10 min (AC6).
- **SS2** `FIXED`: the PP, FT, TR, ME and ST rules do not apply to Study B.
- **SS3** Wording for the thesis (ADR-003):
  - lead time = interval;
  - no retraining per interval;
  - the 4-min result is matched by persistence;
  - do not call LSTM/GRU "most robust to coarser sampling".
- **SS4** Future work / journal paper: a fixed-lead comparison with retraining per interval.
- **SS5** `FIXED` (user 2026-11-29, D21 = b): the current `transformer_sampling.ipynb` has the same ×2 training-input scale mismatch as the 10-min Transformer (§17 RV4), so the Transformer rows of Tables 6.3/6.4 come from that code.
  - **Chosen (b):** re-run only `transformer_sampling.ipynb` with min-max scaling fitted on the training split (as the other eight sampling notebooks do) and seed 2021.
  - **Only these two things change.** Everything else stays as run: the architecture, the 10-step look-back, one step ahead, the next-value training at every position, and the as-run weight selection. It stays a Study B as-run model, not the Study A design.
  - Then update its Table 6.3 row (train/validation), Table 6.4 row (test) and Fig 6.12 line.
  - This changes one model's numbers. The 4-min conclusion is unlikely to move, because persistence alone gives it, but see §14 for the wording risk.

## 11. Outputs and reproducibility
- **RP1** `PROPOSED`: every Study A run saves all forecasts in one long format.
  - Columns: `study, model, seed, split (F1…F5 | test), origin_time, h, lead_min, y_true, y_pred` (°C).
  - File: `results/forecasts/studyA/<model>.csv.gz`.
- **RP2** `PROPOSED`: every number in the thesis comes from the saved forecasts (RP1) and the metric CSVs (MT1–MT4). These are read by the two analysis notebooks, `plot_test_metrics.ipynb` (charts and tables, PL1) and `statistical_test.ipynb` (tests, PL2).
- **RP3** `PROPOSED`: each run writes a manifest:
  - the configuration (L, H, epochs, learning rate, batch, parameter count);
  - the seed;
  - the timings;
  - the library versions;
  - the commit hash;
  - the data path, source and hash (DL3).
- **RP4** `FIXED` (G5): numbers enter `results/experiment_results.md` only from RP2 outputs, with the notebook name and date.
- **RP5** `PROPOSED`: notebooks are executed top to bottom and saved with their outputs.
- **RP6** `PROPOSED`: the two analysis notebooks (PL1, PL2) produce exactly the items the thesis needs, in the FG1 chart format.

  | Thesis item | Content |
  |---|---|
  | Table 5.1 | Study A settings and parameter counts (from the manifests). The Study B as-run windows and counts are kept from `results/model_specifications.md`. |
  | Table 6.1 / Fig 6.7 | statistical models + persistence: train/val MSE and MAE (mean ± sd over 5 folds) at h = 1 and h = 6; fold-wise plot |
  | Table 6.2 / Fig 6.8 | deep-learning and foundation models: the same |
  | Fig 6.9 | paired t-test p-value heat maps at h = 1 and h = 6 (16 models) |
  | Figs 6.10 / 6.11 | test MSE and MAE at h = 1 and h = 6 (statistical + persistence / deep + foundation) |
  | **New figure** | test RMSE against lead time (10–60 min) for every model, with persistence as the reference line |
  | **New table** | DM test results at h = 1 and h = 6 (Holm-adjusted p-values) |
  | Table 6.4 / Fig 6.12 | persistence row/line (SS1); new Transformer row (SS5) |
  | CSV | every metric at every h, for `results/experiment_results.md` |

  The new figure and table shift the Ch 6 numbering; `/thesis-format` renumbers them.
- **MO1** `PROPOSED`: model files.
  - Only the **final** model of each type (trained on all development rows) is saved, with its scaler, in `models/studyA/<model>/` (and `models/studyB/transformer/` for the SS5 re-run).
  - Fold models are not saved; their forecasts are (RP1).
  - Files are copied to Drive with the results (DL6). Files over 50 MB are kept on Drive only, not committed.
- **RP7** `PROPOSED`: pin the environment.
  - `requirements.txt` leaves numpy, pandas, statsmodels and pmdarima unpinned and does not list the TimesFM (`transformers`) and Chronos (`chronos-forecasting`) packages.
  - Pin the versions that run, add the missing packages, and log `pip freeze` with each run.

## 11b. Clean start, metric files, analysis notebooks and charts

### Clean start
- **CL1** `FIXED` (user 2026-11-29): before the new round starts, the repo folders `results/` and `models/` are emptied, so no old file can be mixed with new results.
- **CL2** `PROPOSED`: safeguards for CL1.
  - **Archive first:**
    - `models/` (13 files) and `results/untouched_test_metrics.csv` are tracked in git, so they stay recoverable from history.
    - The 21 PNG charts in `results/` are git-ignored and exist nowhere else in the repo.
    - Both folders are therefore copied to an archive outside the repo before anything is deleted: `../Repos/archive/2026-11-29_before_rerun/` on this computer, and to Drive `MSC Research Thesis/archive/2026-11-29_before_rerun/` when Drive is available. The deletion proceeds only after the copy has been checked (same file count and sizes).
  - The deletion is done once, by a small clean step (`common/clean.py`). It lists the files and asks for confirmation. It runs **only at the start of the round**, never inside a model notebook, so one notebook can never wipe another's results.
  - Old metric files written into the Drive `sampling/` data folder by the old sampling notebooks are left alone. They are data-folder leftovers and are not read by any new code (DL6).
- **CL3** `PROPOSED`: after the clean step, `results/sampling_test_metrics.csv` and `results/sampling_fit_metrics.csv` are first filled with the **as-run** rows of the eight sampling notebooks that are not re-executed (SS0c), with `source = as-run`.
  - The values come from their saved outputs (the same numbers as `results/experiment_results.md` §6, and as the `*_interval_metrics.csv` / `*_fit_metrics.csv` files they wrote to Drive).
  - Without these rows, Tables 6.3/6.4 and Fig 6.12 could not be drawn after the clean step.

### Metric files updated by every notebook
- **MT1** `FIXED` (user 2026-11-29): every notebook that evaluates on test data writes its test metrics into a shared CSV as its last step.
  - Files:
    - Study A → `results/test_metrics.csv`;
    - Study B → `results/sampling_test_metrics.csv`.
  - The final charts are drawn only from these files.
- **MT2** `PROPOSED`: the write is an **update, not an overwrite**.
  - A notebook replaces only its own model's rows: Study A keyed by model and h; Study B by model and interval. All other rows are kept.
  - The write goes through `common/io.py`, which writes to a temporary file and then renames it, so a crash cannot leave a half-written file.
  - **Study A columns:**
    - `study, model, family, h, lead_min, n_origins, mse, rmse, mae`;
    - `run_id, timestamp_utc, config_sha256, commit`.
  - **Study B columns:**
    - `model, family, interval_min, n_rows, mse, rmse, mae, r2, source`;
    - `run_id, timestamp_utc`.
- **MT1b** `PROPOSED`: Study B notebooks also write their training and validation metrics (Table 6.3) into `results/sampling_fit_metrics.csv`.
  - Columns: `model, family, split, n_rows, mse, rmse, mae, source, run_id`.
  - The same update rule applies (MT2).
- **MT3** `PROPOSED`: in the same way, every Study A notebook writes its per-fold training and validation metrics into `results/fold_metrics.csv`.
  - Columns: `model, family, fold, h, split, mse, rmse, mae, run_id`.
  - This file feeds Tables 6.1/6.2, Figs 6.7/6.8 and the fold-level tests.
- **MT4** `PROPOSED`: every value in these CSVs is computed by `common/metrics.py` from the saved forecasts (RP1), so the CSVs and the forecast files can never disagree (AC9).

### Analysis notebooks (replace the planned `evaluation/score.ipynb`)
- **PL1** `FIXED` (user 2026-11-29): `plot_test_metrics.ipynb` is updated.
  - It reads only the metric CSVs (`test_metrics.csv`, `fold_metrics.csv`, `sampling_test_metrics.csv`, `sampling_fit_metrics.csv`) and the run manifests. Today it instead parses other notebooks' saved outputs through a registry.
  - **Charts it draws:**
    - Figs 6.10/6.11: test MSE and MAE at h = 1 and h = 6;
    - the new figure of test RMSE against lead time (10–60 min, persistence as reference);
    - Figs 6.7/6.8: fold-wise training and validation MSE;
    - Fig 6.12: sampling intervals, with the persistence line and the re-run Transformer.
  - **Tables it writes, as CSV:**
    - 5.1 (Study A parameter counts from the manifests);
    - 6.1 and 6.2;
    - 6.3 and 6.4.
- **PL2** `FIXED` (user 2026-11-29): `statistical_test.ipynb` is updated to run the tests agreed in §9.
  - Inputs: `fold_metrics.csv` and the forecast files. No hand-typed values.
  - **ST3 fold-level tests** at h = 1 and h = 6 for all 16 models: Friedman, Tukey HSD, Holm-corrected Wilcoxon, paired t-tests.
  - **ST1 Diebold–Mariano tests** at every h, with Holm correction.
  - **Outputs:**
    - the result tables as CSV;
    - the Fig 6.9 heat maps (h = 1 and h = 6);
    - the DM table.
- **PL3** `PROPOSED`: both notebooks run only after all model notebooks have finished. They check:
  - that every expected model is present in the CSVs;
  - for Study A, that every model has all 6 horizons (AC4, AC9).

  If anything is missing, they stop and name what is missing.

### Chart format
- **FG1** `FIXED` (user 2026-11-29): every chart follows the user's IEEE format, kept in one module, `common/plot_style.py`, which holds exactly the current definitions from `plot_test_metrics.ipynb` and `statistical_test.ipynb`:
  - **text and lines:**
    - serif font Times New Roman (fallbacks Times, DejaVu Serif), STIX math;
    - font size 8 for axis labels and titles; 7 for legend and tick labels;
    - line widths 0.6 for axes and ticks, 0.4 for grid and hatching.
  - **resolution:** figure 300 dpi, saved at 600 dpi; `bbox = tight`, padding 0.02 in.
  - **size:** 3.5 in wide (IEEE single column) by default; 7.16 in (double column) only when a figure needs it.
  - **bar charts:**
    - MSE dark grey (0.30), solid; MAE light grey (0.85) with `////` hatching;
    - black edges 0.5; value labels 6 pt;
    - dotted light-grey grid behind the bars.
  - **line charts:**
    - Okabe–Ito colour-blind-safe palette with cycling hollow markers and dash patterns (line 0.9, marker 3.2, marker edge 0.7), so every model stays distinct in greyscale print;
    - persistence drawn as a black dashed reference line.
  - **heat maps:** as the current Fig 6.9 (font 6, 3.5 × 2.9 in, white cell borders 0.3).
  - **files:** each chart saved as PNG (600 dpi) and PDF with the same base name, in `results/figures/`.
- **FG2** `PROPOSED`: no notebook defines its own style. Every chart calls `plot_style.apply()` and its helper functions, so a style change is made once and reaches every figure.

## 12. Acceptance checks (run before any full experiment)
Check values computed 2026-11-28 with short scripts on `data/final_df_002.csv`. They are for testing the code, not thesis numbers.
- **AC1**: persistence, one step, all 1,152 test rows: MSE **2.4946** (matches §6f exactly).
- **AC1b**: persistence with H = 6 on the common origins (FT3/FT4). MSE by h = 1 … 6:

  | Set | n | h1 | h2 | h3 | h4 | h5 | h6 |
  |---|---|---|---|---|---|---|---|
  | Test | 1,147 | 2.5055 | 5.3564 | 7.7177 | 9.5290 | 11.1217 | 12.4707 |
  | Fold 1 | 763 | 3.9454 | 7.5168 | 9.9636 | 11.8647 | 13.8219 | 15.5557 |
  | Fold 2 | 763 | 2.4857 | 4.7880 | 6.6032 | 7.4643 | 8.7199 | 9.9706 |
  | Fold 3 | 763 | 3.0812 | 5.9625 | 8.6208 | 10.2847 | 11.7908 | 12.2902 |
  | Fold 4 | 763 | 2.5842 | 4.7170 | 5.9490 | 6.4583 | 7.4744 | 8.3956 |
  | Fold 5 | 763 | 3.6733 | 6.5416 | 9.2720 | 11.1705 | 11.8218 | 12.8673 |
- **AC2**: ARIMA(1,0,5) fitted on development, updated with the test values (no refit), one step on 1,152 rows: MSE **2.3913** (matches §6f).
- **AC3**: assert that no training target index is ≥ the first validation (or test) row (FT5).
- **AC4**: assert that all 16 models have identical (split, origin, h) keys (FT4).
- **AC5**: assert that the scaler's min and max equal those of the training rows (PP1).
- **AC6**: the Study B persistence notebook gives 0.3278 / 0.7516 / 1.0977 / 1.5672 / 2.2016 (SS1).
- **AC7**: ARIMA(1,0,5) with H = 6 from the filtered state on the 1,147 test origins: MSE by h = **2.4017, 4.8464, 6.6455, 7.8391, 8.7822, 9.4894**.
- **AC8**: the loader picks the local file when it exists, never mounts Drive in that case, and the hash matches DL3.
- **AC9**: every row of `test_metrics.csv` and `fold_metrics.csv` equals the value recomputed from the forecast files (MT4).

## 13. Order of work (only after approval, G2)
0. Clean start: archive, then empty `results/` and `models/` (CL1–CL2); fill in the Study B as-run rows (CL3).
1. `config.yml` (CF1–CF2) and the `common/` module (including `plot_style.py`, FG1; `clean.py`, CL2):
   - `config.py` (CF3);
   - `paths.py` (DL2–DL4);
   - `data.py` (SP1–SP4, SP6);
   - `windows.py` (FT3, FT5);
   - `scaling.py` (PP1);
   - `baselines.py` (FT7, FT8);
   - `metrics.py`;
   - `dm_test.py`;
   - `io.py` (RP1, RP3).
2. Persistence (new `statistical-models/notebooks/persistence_forecast.ipynb`) and the statistical models (CPU), then AC1, AC1b, AC2, AC7 and AC8. This proves the pipeline before any GPU time.
3. One deep model end to end (LSTM), with AC3–AC5.
4. The other trained models, then the foundation models.
5. Study B:
   - refactor the nine sampling notebooks to `config.yml` (SS0b), with the smoke-run check;
   - persistence notebook `statistical-models/notebooks/persistence_sampling.ipynb` (AC6);
   - re-run `transformer_sampling.ipynb` with min-max scaling (SS5).
6. Loader-only change in the EDA notebooks and `main.ipynb` (DL5).
7. `statistical_test.ipynb` and `plot_test_metrics.ipynb` (PL1–PL3, FG1), then `results/experiment_results.md`, then ADR-003 and the thesis (version_8).

**Who runs what:**
- Claude writes the code and runs the CPU checks on this computer: AC1, AC1b, AC2, AC7, AC8, the smoke runs, and the statistical and persistence notebooks if they run in reasonable time.
- The user runs the GPU notebooks (deep-learning and foundation models, and the Transformer sampling re-run) in Colab or on a GPU machine, then commits the outputs.

Size: 9 trained models × (5 folds + final) = 54 fits, plus the statistical models (CPU; SARIMA slowest) and foundation-model inference (≈ 5,000 origins each).

## 14. Thesis impact (after the results, through ADR-003)
- **Ch 3:** Objective 2 forecasts 10–60 min ahead; Objective 3 unchanged.
- **Ch 4:** §4.1.6 applications section; literature for the 60-min horizon (`experiments/research_heater_response_time.md`, after the user checks the sources).
- **Ch 5:**
  - §5.1.1 normalisation: training-rows-only min-max for every trained model in both studies. The Transformer log-return exception is removed (D18, D21).
  - §5.2:
    - 72-step look-back and 6 outputs for every Study A model;
    - Transformer head (D20);
    - Hybrid (MD5);
    - statistical models evaluated by rolling origin (replaces the version_7 C2 sentence);
    - persistence;
    - foundation-model context.
  - Table 5.1: two configurations (Study A new; Study B as run).
  - §5.3: unchanged, plus the persistence row and the SS3 wording.
  - §5.4: metrics per lead time; DM test (references to confirm); t-tests at 10 and 60 min.
  - Justification of the 60-min horizon.
- **Ch 6:** Tables 6.1/6.2 and Figs 6.7–6.11 rebuilt; new lead-time figure and DM table; persistence row in Table 6.4/Fig 6.12; the §6.3 text mentions persistence.
- **Study B Transformer re-run (SS5):** its numbers change in Tables 6.3/6.4, Fig 6.12, §6.3, §7.3 and any Ch 8/Abstract sentence that quotes it.
  - Today the thesis says **all nine** models meet RMSE < 1.0 °C at 4 min (the Transformer at 0.890 °C).
  - If the re-run Transformer fails at 4 min, that sentence must change (e.g. "eight of the nine models and persistence"). The 4-min answer itself rests on persistence (SS3).
  - Check this before the text update.
- **Ch 7, Ch 8 and the Abstract:** reworded around the measured gains at 10 and 60 min. The limitations are:
  - one run per model;
  - no re-tuning for the new window and horizon;
  - fixed epochs without early stopping;
  - statistical models use the whole history, the deep models 12 h;
  - Study B: lead time = interval and no retraining.

## 15. Decision register
| ID | Topic | Status | Options | Recommendation | User answer |
|---|---|---|---|---|---|
| D1 | Statistical evaluation | **FIXED** 2026-11-28 | a / b / c (ADR-003) | a | (a) plus multi-step extension |
| D7 | Horizon | **FIXED** 2026-11-28 | 20 / 60 / 120 min | 20, 60, 120 | **60 min** (H = 6) |
| D8 | Model set | **FIXED** 2026-11-28 | keep all / drop four | drop four | **Keep all** |
| D9 | Look-back (Study A) | **FIXED** 2026-11-28 | 10 / 36 / 72 | 36 | **12 h = 72 steps** |
| D10 | Study B redesign | **FIXED** 2026-11-28 | thesis / journal | thesis | **Unchanged**; fixed-lead study = future work |
| D11 | Scope check with the supervisor | **FIXED** 2026-11-28 | | | **Confirmed** |
| D12 | Foundation-model context | **FIXED** 2026-11-28 | same L / own longer | same L | **72 steps** |
| D13 | Stopping rule | **FIXED** 2026-11-28 | all epochs / early stopping / median epoch | early stopping | **All epochs, final weights** |
| D14 | Fold-level tests | **FIXED** 2026-11-28 | keep / reduce | reduce | **Keep current** |
| D15, D16 | Study B look-back, interval criterion | n/a | | | Study B unchanged |
| D17 | Runs per model | **FIXED** 2026-11-28 | 1 / 3 / 5 | 3 | **1, as now**, seed 2021 (approved with the spec) |
| D18 | Transformer scaling | **FIXED** 2026-11-28 | log-returns / min-max | min-max | **Min-max** |
| D19 | Hybrid multi-step | **FIXED** 2026-11-28 | a / b | a | **(a)** |
| DA7 | 2-min column | **FIXED** 2026-11-28 | | | **Average** |
| DL1 | Data loading | **FIXED** 2026-11-28 | | | **Local `data/` first, then Drive** |
| CL1 | Clean start | **FIXED** 2026-11-29 | | | **Empty `results/` and `models/` before the round** (archive first, CL2) |
| MT1 | Test metrics | **FIXED** 2026-11-29 | | | **Each notebook updates the shared metrics CSV** |
| PL1, PL2 | Analysis notebooks | **FIXED** 2026-11-29 | | | **Update `plot_test_metrics` and `statistical_test` to the agreed tests and charts** |
| FG1 | Chart format | **FIXED** 2026-11-29 | | | **The user's IEEE format, one style module** |
| CF1 | Parameters and paths | **FIXED** 2026-11-29 | | | **One `config.yml`; notebooks are not edited to retrain** |
| D20 | Transformer output head | **FIXED** 2026-11-29 | a / b | a | **(a) direct 6 outputs** |
| D21 | Study B Transformer scale mismatch | **FIXED** 2026-11-29 | a / b | b | **(b) re-run that notebook with min-max** |
| SS0b | Study B code | **FIXED** 2026-11-29 | | | **Refactor to `config.yml`; method unchanged** |
| — | Whole spec | **APPROVED** 2026-11-29 | | | **Approved by the user** |
| ME7 | Objective 2 choice of model | **FIXED** 2026-11-29 | ME7 rule / other | ME7 | **Confirmed** |

## 16. Horizon evidence
- `experiments/research_heater_response_time.md`:
  - No study measured a biomass thermal-oil heater.
  - Comparable biomass hot-water and steam plants settle in ≈30–45 min; with the loop time this gives ≈35–45 min at the coil inlet.
  - MPC studies of biomass furnaces use 30-min horizons; a biomass boiler forecasting study uses 60/120/180 min.
- The user chose **60 min** (D7).
- Still needed before citing: the user checks each source. A lag check on our own SCADA data would add evidence if a fuel-feed signal exists among the 36 features.

## 17. Repo review against this spec (2026-11-28, read-only)
| ID | Finding in the current code | Effect | Handled by |
|---|---|---|---|
| RV1 | Scaler fitted on the whole series, test set included (LSTM, GRU, DLinear, N-BEATS, PatchTST, TimeMixer) | small leakage in the old numbers | PP1 |
| RV2 | Validation/test windows built inside each block | models scored on different rows (FT4 table) | FT2–FT4 |
| RV3 | LSTM/GRU split pairs, not rows | dev/test boundary one row off; 1,151 test rows | SP6 |
| RV4 | Transformer inputs ×2 in training, ×1 in validation/test (10-min **and** 2-min notebooks) | train/test scale mismatch | PP2 (Study A); D21 (Study B) |
| RV5 | Transformer trained on next-value prediction at every position | needs a 6-output design | D20 |
| RV6 | No seed in 5 of 9 Study A notebooks (LSTM, GRU, DLinear, N-BEATS, Transformer) and in 5 of 9 sampling notebooks | reruns are not reproducible; Study B must not be re-executed | TR3; DL5 |
| RV7 | `fillna(0)` in every notebook (no missing values exist) | none so far | DA4 |
| RV8 | Loaders: 10-min notebooks read Drive only (local path commented out); SARIMA local only; sampling notebooks Drive only; EDA `../dataset/` (not in repo); `main.ipynb` an absolute path on another computer | notebooks fail outside one setup | DL1–DL5 |
| RV9 | `statistical_test.ipynb` uses hand-typed per-fold MSE values; `plot_test_metrics.ipynb` parses other notebooks' outputs | transcription risk | MT1–MT4, PL1, PL2 |
| RV10 | `requirements.txt` partly unpinned; TimesFM/Chronos packages missing | environment drift | RP7 |
| RV11 | Hybrid `auto_arima` can choose d = 1 | its correction does not fade at longer steps | MD5 wording |
| RV12 | TimesFM context 72 is not a multiple of its 32-step patch | padded internally | FT9 (accepted) |
| RV13 | Sampling notebooks write metric files into the Drive data folder | data and results mixed | DL6 |
| RV14 | SARIMA training MSE inflated by its seasonal start-up | odd Table 6.1 value | ME6 |
| RV15 | DLinear batch 32 vs 64; learning-rate schedules and clipping differ by model | as-run choices, not errors | MD7 (documented in Table 5.1) |
| RV16 | **Consistent, no action:** MSE loss, Adam, 200 epochs, unshuffled batches, no early stopping in Study A, metrics on °C | – | – |

## 17b. Pre-freeze check (2026-11-29)
A full read of this file against the repo findings (§17), the thesis captions (Table 5.1, Tables 6.1–6.4, Figs 6.7–6.12) and the decision register.

| # | Gap found | Fixed by |
|---|---|---|
| P1 | Table 6.3 (2-min training/validation) had no metrics file after the clean step, and the Transformer re-run changes its row | MT1b, CL3, PL1 |
| P2 | SS5 did not say what stays the same in the Transformer re-run | SS5 (only the scaling and seed change) |
| P3 | No rule for which model files are saved; 54 fits would fill `models/` | MO1 |
| P4 | Figures are git-ignored, so "commit the results" would not keep them | DL6 note |
| P5 | The archive before the clean depended on Drive access only | CL2 (local archive outside the repo, then Drive) |
| P6 | The sampling smoke run could overwrite the as-run notebook outputs | SS0c (temporary copy, `config_trial.yml`) |
| P7 | No rule for choosing "the best model" from many horizons, so Ch 6–8 could use different criteria | ME7 (confirmed by the user) |
| P8 | The Transformer re-run can break the thesis wording "all nine models meet RMSE < 1.0 °C at 4 min" | §14 risk note |
| P9 | Missing names: Study A and Study B persistence notebooks; who runs what | §13 |
| P10 | AC8/AC9 out of order; config keys for the models/figures folders and the TimesFM frequency missing | §12, CF2 |

**Checked and consistent:**
- every rule ID referenced in another rule exists;
- every FIXED rule matches the user's answer in §15;
- no rule contradicts another (Study B rules SS0–SS5 vs SS2, DL5 vs SS0c, CF6 vs DL5, MT vs PL, FG vs RP6);
- the counts (origins 763 / 1,147, samples 691 … 4,531) follow from FT3/FT5 with L = 72 and H = 6;
- every Ch 6 table or figure has a source rule (RP6, PL1, PL2).

## 18. Change log
| Version | Date | Change |
|---|---|---|
| v1 | 2026-11-28 | Created from ADR-003 §2c and a read-only check of the repo. |
| v1 (draft edits) | 2026-11-28 | D7, D8, D9, D10, D11, D12, D13, D14, D17, D18, D19 and DA7 fixed by the user. Study B kept as it is. |
| v1 (review) | 2026-11-28 | Full repo review (§17). Added DL1–DL6 (local-first data loading, user requirement), SP6, FT12, MD7, MD8/D20, SS5/D21, ME6, RP6, RP7, exact acceptance values (AC1b, AC7, AC8). Corrected MD5 (d = 1 case). DA3 set to n/a. Earlier fixed-lead Study B rules removed (future work, SS4). |
| v1 (draft edit) | 2026-11-29 | Added FT13 (how each model produces the 6 steps) and clarified R0.1. Added §2c `config.yml` (CF1 fixed by the user; CF2–CF6). |
| v1 (draft edit) | 2026-11-29 | D20 = a and D21 = b fixed. SS0b: the sampling notebooks are refactored to `config.yml` with the method unchanged and are not re-executed (except the Transformer). All decisions closed. |
| v1 (draft edit) | 2026-11-29 | Added §11b: clean start (CL1–CL3); metric CSVs updated by every notebook (MT1–MT4); `plot_test_metrics` and `statistical_test` as the two analysis notebooks (PL1–PL3), replacing the planned `evaluation/score.ipynb`; the user's IEEE chart format in one style module (FG1–FG2); AC9. |
| v1 (pre-freeze check) | 2026-11-29 | §17b: gaps P1–P10 fixed (MT1b, MO1, ME7, SS5, SS0c, CL2, CL3, DL6, PL1, §13, §14). |
| **v1 APPROVED** | 2026-11-29 | Approved by the user; frozen (G3). ME7 confirmed. |
