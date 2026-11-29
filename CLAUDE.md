# CLAUDE.md: thesis experiment repo

Experiments for the MSc thesis *Evaluation of Forecasting Models and Sampling Frequencies for Time Series Data in a Biomass Heater*. The target is the **serpentine coil inlet temperature**, forecast from its own history (univariate).

## The spec is the authority
- **`docs/specifications_v1.md` governs every code change.** It is a copy of the frozen master in the thesis folder (`../../Submission for September/experiments/specifications_v1.md`), approved 2026-11-29. Code that disagrees with it is a bug.
- **Never edit the spec here.** If a rule must change, stop and tell the user. Changes are made as `specifications_v2.md` in the thesis folder first, then copied here.
- Cite the rule you implement in a code comment, e.g. `# spec FT3`.
- If the spec does not cover something, ask the user. Do not guess.

## Work rules
- **Branch:** work only on `multi-step-ahead-forecast`. Do not touch `main` or `one-step-ahead-forecast`.
- **Order:** follow spec §13 step by step, starting with step 0 (archive, then clean `results/` and `models/`, CL1–CL3) and step 1 (`config.yml` and `common/`). **Stop after each step** for the user's review.
- **Commits:** only when the user asks. Use plain-English messages that name the spec rules covered.
- **Never edit `data/`.** The data files are checked by SHA-256 (spec DL3).
- **No hard-coded parameters or paths in notebooks.** Everything comes from `config.yml` through `common/config.py` (CF1–CF6).
- **Data loading:** local `data/` first, Google Drive only as a fallback (DL1–DL6).
- **Study B (sampling notebooks):**
  - Refactor the code to `config.yml` without changing the method (SS0b).
  - **Do not re-execute them**, except `transformer_sampling.ipynb` (SS5).
  - Smoke runs use a temporary copy and `config_trial.yml` (SS0c).
- **Before any full run**, the acceptance checks in spec §12 must pass, with the exact values given there.
- **Charts:** only through `common/plot_style.py`, in the user's IEEE format (FG1–FG2).
- **Who runs what:** Claude writes the code and runs the CPU checks. The user runs the GPU notebooks in Colab or on a GPU machine (§13).

## Results reach the thesis only through the thesis folder
- New numbers go into the thesis only via `../../Submission for September/results/experiment_results.md`, traced to an executed notebook (G5). That update is done in the thesis project, not here.
- `docs/results.md` in this repo is stale. Do not use it as a source.
