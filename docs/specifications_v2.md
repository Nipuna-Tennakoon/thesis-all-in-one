# Specifications v2: AR and ARIMA in the sampling-interval study (Study B)

| | |
|---|---|
| **Status** | **APPROVED for implementation** (user, 2026-12-02: "create V2 for AR and ARIMA test … create one notebook for both in statistical models folder … I can run it locally"). |
| **Builds on** | `specifications_v1.md` (frozen 2026-11-29). Every v1 rule stays in force; v2 only **adds** the rules below and **records** one as-run deviation (V2-R1). |
| **Repo copy** | `../Repos/thesis-all-in-one/docs/specifications_v2.md` (identical; never edited in the repo). |
| **Why** | The thesis recommends AR (Ch 6, ME7), but Study B (Objective 3) tested only the nine deep learning models and persistence. These rules test AR and ARIMA at the 2, 4, 6, 8 and 10-minute intervals in the same way, so the recommended model is also tested at the recommended interval. CPU only; no deep model is trained again (user decision of 2026-12-01). |

## V2-R1 Record: SARIMA seasonal period as run (deviation from v1 MD3/MD6)
- v1 MD3/MD6 fixed SARIMA(1,0,5)(1,1,1)₁₂₀. The Study A run used **(1,0,5)(1,1,1)₆**: `config.yml` was changed from `[1, 1, 1, 120]` to `[1, 1, 1, 6]` in commit `1869090`, and the fitted parameters are named `ar.S.L6` and `ma.S.L6`.
- **Reason (user, 2026-12-02):** a seasonal period of 6 steps equals the 60-minute forecast horizon.
- All SARIMA numbers in `results/experiment_results.md` §0 are for s = 6. The `config.yml` comment that still says "s = 120" is corrected (comment only, no setting changes).

## V2-SB1 Scope
- **Added to Study B:** AR and ARIMA, as two new rows in the sampling tables (Table 6.4 train/validation, Table 6.5 test) and two new lines in the sampling figure.
- **Not added:**
  - **SARIMA.** Its seasonal period is defined in steps. s = 6 means 60 minutes only at 10-minute steps; on 2-minute data it would be a 12-minute season. Because the study applies one fitted model to every interval without refitting (V2-SB4), the seasonal lag would also change its meaning at each interval.
  - **MA.** It was the weakest statistical model in Study A.
- **Nothing else changes.** The nine deep learning rows and the persistence row stay as they are (v1 SS0, SS1, SS5).

## V2-SB2 Models (same specification as Study A)
- **AR:** order 5 with a constant (statsmodels `AutoReg`, least squares).
- **ARIMA:** (1,0,5) with a constant (statsmodels `ARIMA`, `enforce_stationarity` and `enforce_invertibility` true).
- Orders are **not** searched again on the 2-minute data. The tested model is the one recommended in Ch 6, re-estimated on 2-minute data.
- The settings live in `config.yml` under `study_b.models.ar` / `study_b.models.arima` (CF1, CF3). The notebook checks that they equal `models.ar` / `models.arima` (AC-V2-4).

## V2-SB3 Fitting
- Parameters are estimated **once**, on the 2-minute **training** file only (5,032 rows, °C, no scaling).
- The validation file is not used for fitting. The deep models used it only to keep their best epoch, a choice the statistical models do not have.
- No refitting at any interval: the same coefficients are applied at 2, 4, 6, 8 and 10 minutes, as the deep models keep their 2-minute weights (SS3, no retraining).

## V2-SB4 Forecasts and scored rows
- **Lead time:** one step ahead in every file, so the lead time equals the sampling interval (SS3).
- **Data used:** each evaluation file (train, validation and each test file) is processed on its own, as the deep models built their windows inside each file. No reading from another file or from after the forecast origin is used.
- **AR:** ŷ(t+1) = c + φ₁y(t) + … + φ₅y(t−4), from the observed readings.
- **ARIMA:** one Kalman-filter pass over the file with the fixed parameters; ŷ(t+1) is the one-step forecast from the filtered state at t (as v1 FT8, with h = 1).
- **Scored rows:** targets from row index 5 to the last row (`first_scored_row: 5`, the first row with five observed lags), the same rows for both models. This gives n − 5 pairs per file:

  | File | Rows | Pairs |
  |---|---|---|
  | Test, 2 min | 2,517 | 2,512 |
  | Test, 4 min | 1,259 | 1,254 |
  | Test, 6 min | 839 | 834 |
  | Test, 8 min | 630 | 625 |
  | Test, 10 min | 504 | 499 |
  | Train | 5,032 | 5,027 |
  | Validation | 838 | 833 |

  Persistence scores n − 1 pairs. The four-row difference is stated in the thesis note to Table 6.5.

## V2-SB5 Metrics and outputs
- MSE, RMSE, MAE (°C², °C) and R², with `common.study_b.error_metrics`, exactly as for the other Study B rows.
- **Rows written** through `common.study_b.save_outputs` (MT1, MT1b, MT2, RP3, DL6), with `source = new` (as persistence):
  - `results/sampling_fit_metrics.csv`: train and validation rows (Table 6.4);
  - `results/sampling_test_metrics.csv`: one row per interval (Table 6.5).
- One run manifest per model (`<run_id>_B_ar`, `<run_id>_B_arima`), with the fit time and parameter count.
- The fitted parameters go to `models/studyB/<model>/parameters.json` (MO1).

## V2-SB6 Acceptance checks (in the notebook, before anything is written)
- **AC-V2-1:** the AR one-step forecasts equal statsmodels `AutoReg(y, 5, trend="c").predict(params, start=5, end=n−1)` on every file (max |difference| < 1e-9).
- **AC-V2-2:** the ARIMA one-step forecasts equal statsmodels `ARIMA(y, …).filter(params).predict(start=5, end=n−1)` on every file (max |difference| < 1e-6).
- **AC-V2-3:** the pair counts equal the V2-SB4 table.
- **AC-V2-4:** `study_b.models.ar/arima.settings` equal the Study A specification in `models.ar/arima` (order, trend, estimator flags).
- **AC8** for every data file (local copy, SHA-256 as in DL3).

## V2-SB7 Code changes allowed by this version
- `config.yml`: the two new `study_b.models` entries; the SARIMA comment fix (V2-R1).
- `common/study_b.py`: one-step helpers for AR and the state-space models (they reuse `common/baselines.py`).
- `common/io.py`: `save_final_parameters` can also write to `models/studyB/` (new optional argument; Study A behaviour unchanged).
- `tests/`: tests for the helpers (AC-V2-1, AC-V2-2) and the config entries.
- **New notebook** `statistical-models/notebooks/ar_arima_sampling.ipynb` (both models, CPU, run locally by the user).
- `plot_test_metrics.ipynb` needs **no** change: it reads every Study B model listed in `config.yml`. Run it again after the new notebook so that Table 6.4, Table 6.5 and the sampling figure include the two new rows.

## V2-SB8 Thesis impact (after the results, through a new ADR)
- §5.3: AR and ARIMA added to the sampling study.
- Tables 6.4 and 6.5 and Fig 6.9: two rows/lines each.
- §6.3 and §7.3: the 4-minute statement, which will cover eleven models if both stay below 1.0 °C.
- §7.5: the limitation about the statistical models is then no longer needed.
- §8.1, §8.3 and the Abstract only if a number they quote changes.
- Numbers reach the thesis only through `results/experiment_results.md`, after a cross-check against the executed notebook (G5).

## Change log
| Date | Change |
|---|---|
| 2026-12-02 | v2 created: V2-R1 (SARIMA s = 6 record) and V2-SB1 to V2-SB8 (AR and ARIMA in Study B). |
