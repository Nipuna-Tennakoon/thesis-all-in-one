"""The analysis of the round: completeness checks, Diebold-Mariano tests, the fold-level
tests, the Objective 2 choice of model and the thesis tables (spec PL1-PL3, ST1-ST3, ME2-ME5,
ME7, RP2, RP6).

Inputs are only the metric CSVs, the forecast files and the run manifests (RP2, PL1, PL2);
nothing is typed in by hand (RV9). The two analysis notebooks call these functions:
`statistical_test.ipynb` (tests, PL2) and `plot_test_metrics.ipynb` (charts and tables, PL1).
"""
from __future__ import annotations

import json
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from common import io, metrics
from common.dm_test import dm_test, holm

if TYPE_CHECKING:  # type hints only
    from common.config import Config


def save_table(cfg: Config, frame: pd.DataFrame, name: str):
    """spec PL1, PL2, RP6: write a result table as results/tables/<name>.csv."""
    from common.paths import tables_dir
    path = tables_dir(cfg) / f"{name}.csv"
    io.atomic_write_csv(frame, path)
    print(f"table: {path}")
    return path


# --- inputs and their checks (PL3, AC4, AC9) --------------------------------------------------

def study_a_tables(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """spec PL3: test_metrics.csv and fold_metrics.csv, after checking that every model of
    cfg.scoring.test_models is there with all H horizons, every fold, and training rows for
    every model except the foundation models (ME6). Stops and names what is missing."""
    from common.paths import metrics_file
    test = io.read_table(metrics_file(cfg, "test"), io.STUDY_A_TEST)
    fold = io.read_table(metrics_file(cfg, "fold"), io.FOLD)
    horizons = set(range(1, cfg.study_a.horizon + 1))
    folds = set(range(1, cfg.study_a.n_folds + 1))
    missing = []
    for model in cfg.scoring.test_models:
        got = set(test.loc[test["model"] == model, "h"])
        if got != horizons:
            missing.append(f"test_metrics.csv: {model} has h {sorted(got)}, expected {sorted(horizons)}")
        splits = ["val"] if cfg.models[model].family == "foundation" else ["train", "val"]
        for split in splits:
            rows = fold[(fold["model"] == model) & (fold["split"] == split)]
            have = set(zip(rows["fold"], rows["h"]))
            want = {(k, h) for k in folds for h in horizons}
            if have != want:
                missing.append(f"fold_metrics.csv: {model} {split} has {len(have & want)} of "
                               f"{len(want)} (fold, h) rows")
    if missing:
        raise AssertionError("The metric files are incomplete (PL3):\n  " + "\n  ".join(missing))
    test = test[test["model"].isin(cfg.scoring.test_models)].reset_index(drop=True)
    fold = fold[fold["model"].isin(cfg.scoring.test_models)].reset_index(drop=True)
    print(f"PL3: passed: {len(cfg.scoring.test_models)} models, all {len(horizons)} horizons and "
          f"{len(folds)} folds present")
    return test, fold


def study_a_forecasts(cfg: Config, test: pd.DataFrame, fold: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """spec RP1, AC4, AC9: every model's forecast file; the models share the same (split,
    origin, h) keys (AC4), and the test rows and the validation fold rows equal the values
    recomputed from the files (AC9). The split = train rows have no forecast file (user
    decision 2026-11-29): each model notebook checked them when it wrote them."""
    forecasts = {m: io.read_forecasts(cfg, m) for m in cfg.scoring.test_models}
    metrics.check_common_origins(forecasts)                                        # AC4
    time_index = _time_index(cfg)
    for model, frame in forecasts.items():
        metrics.check_origin_set(frame, cfg, time_index)
        run = {k: test.loc[test["model"] == model, k].iloc[0]
               for k in ("run_id", "timestamp_utc", "config_sha256", "commit")}
        metrics.recompute_check(test[test["model"] == model], metrics.test_metrics_rows(frame, cfg, run),
                                ("model", "h"))
        stored_val = fold[(fold["model"] == model) & (fold["split"] == "val")]
        recomputed = metrics.fold_metrics_rows(frame, None, cfg, run)
        metrics.recompute_check(stored_val, recomputed, ("model", "fold", "h", "split"))
    print(f"AC4: passed: all {len(forecasts)} models have the same (split, origin, h) keys")
    print("AC9: passed: test rows and validation fold rows equal the values recomputed from the "
          "forecast files")
    return forecasts


def _time_index(cfg: Config) -> pd.DatetimeIndex:
    from common.data import load_study_a
    return load_study_a(cfg).time


def manifests(cfg: Config, test: pd.DataFrame) -> dict[str, dict]:
    """The run manifest of each model's rows in test_metrics.csv (RP3), by run_id."""
    from common.paths import manifests_dir
    out = {}
    for model in cfg.scoring.test_models:
        run_id = test.loc[test["model"] == model, "run_id"].iloc[0]
        path = manifests_dir(cfg) / f"{run_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"No manifest {path.name} for {model} (RP3).")
        out[model] = json.loads(path.read_text(encoding="utf-8"))
    return out


# --- Diebold-Mariano tests (ST1, ST2) ----------------------------------------------------------

def test_errors(forecasts: dict[str, pd.DataFrame], model: str, h: int) -> np.ndarray:
    """The test-set errors y_pred - y_true of one model at step h, in origin order."""
    frame = forecasts[model]
    rows = frame[(frame["split"] == "test") & (frame["h"] == h)].sort_values("origin_time")
    return (rows["y_pred"] - rows["y_true"]).to_numpy("float64")


def dm_table(cfg: Config, forecasts: dict[str, pd.DataFrame], test: pd.DataFrame) -> pd.DataFrame:
    """spec ST1: DM tests on the test set at every h: each model vs persistence, each model vs
    ARIMA, and the best model at that h (lowest test MSE) vs each other model.

    A pair that arises in two comparisons is tested once (its labels are joined). Holm runs
    over all the tests of one horizon (ST1: "Holm correction within each horizon").
    mean_loss_diff < 0 means model_a has the smaller squared error.
    """
    s = cfg.scoring
    models = list(s.test_models)
    rows = []
    for h in range(1, cfg.study_a.horizon + 1):
        at_h = test[test["h"] == h].set_index("model")["mse"]
        best = at_h.loc[models].idxmin()
        pairs: dict[tuple[str, str], list[str]] = {}

        def add(a: str, b: str, label: str) -> None:
            if a == b:
                return
            key = (a, b) if (b, a) not in pairs else (b, a)
            pairs.setdefault(key, []).append(label)

        for reference in s.dm.compare_with:
            for model in models:
                add(model, reference, f"vs {reference}")
        if s.dm.best_vs_others:
            for model in models:
                add(best, model, "best vs others")
        for (a, b), labels in pairs.items():
            r = dm_test(test_errors(forecasts, a, h), test_errors(forecasts, b, h), h,
                        alternative=s.dm.alternative, hln=s.dm.hln_correction)
            rows.append({"h": h, "lead_min": h * cfg.study_a.step_min, "model_a": a, "model_b": b,
                         "comparison": "; ".join(labels), "best_at_h": best, "n": r.n,
                         "mean_loss_diff": r.mean_loss_diff, "statistic": r.statistic,
                         "p_value": r.p_value})
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    for h, group in table.groupby("h"):
        table.loc[group.index, "p_holm"] = holm(group["p_value"].to_numpy())
    table["significant"] = table["p_holm"] < s.holm_alpha
    undefined = table[table["p_value"].isna()]
    if not undefined.empty:
        print(f"{len(undefined)} DM tests have a non-positive variance estimate; their p-value is "
              "missing (user decision 2026-11-29)")
    return table


def objective2_choice(cfg: Config, forecasts: dict[str, pd.DataFrame], test: pd.DataFrame,
                      dm: pd.DataFrame, runs: dict[str, dict]) -> dict:
    """spec ME7 at h = cfg.scoring.choice_h (60 min):

    1. candidates: models with a significantly lower test error than persistence (DM, Holm);
    2. the most accurate candidate (lowest test RMSE) is the reference;
    3. candidates not significantly different from it (DM, Holm over these comparisons) count
       as equally accurate; among them the simplest is recommended: fewest trainable
       parameters, then the shortest training time of the final model (TR5).
    """
    s = cfg.scoring
    h, reference = s.choice_h, s.reference_model
    at_h = dm[dm["h"] == h]
    candidates = []
    for model in s.test_models:
        if model == reference:
            continue
        row = at_h[((at_h["model_a"] == model) & (at_h["model_b"] == reference))
                   | ((at_h["model_a"] == reference) & (at_h["model_b"] == model))].iloc[0]
        better = row["mean_loss_diff"] < 0 if row["model_a"] == model else row["mean_loss_diff"] > 0
        if better and row["significant"]:
            candidates.append(model)
    if not candidates:
        return {"h": h, "candidates": [], "reference": None, "equally_accurate": [], "recommended": None,
                "finding": f"No model beats {reference} significantly at h = {h} (ME7)."}
    rmse = test[test["h"] == h].set_index("model")["rmse"]
    best = min(candidates, key=lambda m: rmse[m])
    others = [m for m in candidates if m != best]
    tests = [dm_test(test_errors(forecasts, best, h), test_errors(forecasts, m, h), h,
                     alternative=s.dm.alternative, hln=s.dm.hln_correction) for m in others]
    p_holm = holm(np.array([t.p_value for t in tests])) if tests else np.array([])
    equal = [best] + [m for m, p in zip(others, p_holm) if not p < s.holm_alpha]

    def simplicity(model: str) -> tuple[float, float]:
        notes, timings = runs[model]["notes"], runs[model]["timings_s"]
        return (float(notes.get("param_count", np.inf)), float(timings.get("fit test", 0.0)))

    recommended = min(equal, key=simplicity)
    return {"h": h, "candidates": candidates, "reference": best,
            "reference_rmse": float(rmse[best]),
            "best_vs_candidates": pd.DataFrame({"model": others, "p_value": [t.p_value for t in tests],
                                                "p_holm": p_holm,
                                                "mean_loss_diff": [t.mean_loss_diff for t in tests]}),
            "equally_accurate": equal, "recommended": recommended,
            "simplicity": {m: simplicity(m) for m in equal},
            "finding": f"{cfg.models[recommended].name} is recommended at h = {h} (ME7)."}


# --- fold-level tests (ST3), method as in statistical_test.ipynb (commit 512daf2) -------------

def fold_val_mse(cfg: Config, fold: pd.DataFrame, h: int) -> dict[str, np.ndarray]:
    """spec ST3, PL2: the validation MSE of folds 1 .. 5 at step h, per model (display name)."""
    rows = fold[(fold["split"] == "val") & (fold["h"] == h)]
    return {cfg.models[m].name: rows[rows["model"] == m].sort_values("fold")["mse"].to_numpy("float64")
            for m in cfg.scoring.test_models}


def fold_tests(scores: dict[str, np.ndarray], alpha: float) -> dict:
    """spec ST3: the as-run tests, unchanged in method.

    - Friedman chi-square over all models (paired by fold);
    - Tukey HSD on the fold MSE values (alpha);
    - the best model by mean MSE vs each other: one-sided Wilcoxon signed-rank
      (H1: the other model has the larger MSE), Holm-corrected;
    - pairwise paired t-tests (the Fig 6.9 p-value matrix).
    """
    from scipy.stats import friedmanchisquare, ttest_rel, wilcoxon
    from statsmodels.stats.multicomp import pairwise_tukeyhsd
    from statsmodels.stats.multitest import multipletests

    friedman_stat, friedman_p = friedmanchisquare(*scores.values())
    records = pd.DataFrame([(m, v) for m, values in scores.items() for v in values], columns=["model", "mse"])
    tukey = pairwise_tukeyhsd(endog=records["mse"], groups=records["model"], alpha=alpha)
    tukey_df = pd.DataFrame(tukey._results_table.data[1:], columns=tukey._results_table.data[0])
    tukey_df["reject"] = tukey_df["reject"].astype(bool)

    summary = pd.DataFrame({"model": list(scores), "mean_mse": [v.mean() for v in scores.values()],
                            "std_mse": [v.std(ddof=1) for v in scores.values()],
                            "median_mse": [np.median(v) for v in scores.values()]}
                           ).sort_values("mean_mse").reset_index(drop=True)
    best = summary.loc[0, "model"]
    comparisons = []
    for other, values in scores.items():
        if other == best:
            continue
        _, p_raw = wilcoxon(values, scores[best], alternative="greater")
        comparisons.append({"best_model": best, "vs_model": other,
                            "mean_diff_other_minus_best": float((values - scores[best]).mean()),
                            "p_raw": p_raw})
    wilcoxon_df = pd.DataFrame(comparisons)
    reject, p_adj, _, _ = multipletests(wilcoxon_df["p_raw"], method="holm", alpha=alpha)
    wilcoxon_df["p_adj_holm"], wilcoxon_df["significant"] = p_adj, reject
    wilcoxon_df = wilcoxon_df.sort_values("p_adj_holm").reset_index(drop=True)

    names = list(scores)
    p_matrix = pd.DataFrame(np.ones((len(names), len(names))), index=names, columns=names)
    t_rows = []
    for m1, m2 in combinations(names, 2):
        t_stat, p_val = ttest_rel(scores[m1], scores[m2])
        p_matrix.loc[m1, m2] = p_matrix.loc[m2, m1] = p_val
        t_rows.append({"model_1": m1, "model_2": m2, "t_stat": t_stat, "p_value": p_val})
    return {"friedman": {"statistic": float(friedman_stat), "p_value": float(friedman_p)},
            "summary": summary, "tukey": tukey_df, "wilcoxon_holm": wilcoxon_df,
            "paired_t": pd.DataFrame(t_rows).sort_values("p_value").reset_index(drop=True),
            "paired_t_p_matrix": p_matrix}


# --- tables (RP6) ------------------------------------------------------------------------------

def cv_table(cfg: Config, fold: pd.DataFrame, families: tuple[str, ...]) -> pd.DataFrame:
    """spec RP6, ME4: Tables 6.1 / 6.2, train and validation MSE and MAE as mean +- sd over the
    five folds at the reported horizons, for the models of the given families."""
    models = [m for m in cfg.scoring.test_models if cfg.models[m].family in families]
    summary = metrics.cv_summary(fold[fold["model"].isin(models) & fold["h"].isin(cfg.scoring.report_h)])
    rows = []
    for model in models:
        row = {"model": cfg.models[model].name}
        for h in cfg.scoring.report_h:
            for split in ("train", "val"):
                part = summary[(summary["model"] == model) & (summary["h"] == h) & (summary["split"] == split)]
                for metric in ("mse", "mae"):
                    key = f"{split}_{metric}_h{h}"
                    row[key] = ("-" if part.empty else
                                f"{part[f'{metric}_mean'].iloc[0]:.4f} ± {part[f'{metric}_std'].iloc[0]:.4f}")
        rows.append(row)
    return pd.DataFrame(rows)


def test_table(cfg: Config, test: pd.DataFrame) -> pd.DataFrame:
    """spec ME1-ME3, ME5: test MSE, RMSE, MAE by h with the mean over h and the skill against
    persistence, one row per (model, h)."""
    table = test[["model", "family", "h", "lead_min", "n_origins", "mse", "rmse", "mae"]].copy()
    skill = metrics.skill_vs_reference(test.assign(split="test"), cfg.scoring.reference_model)
    table["skill_pct"] = skill["skill_pct"].to_numpy()
    table.insert(1, "name", [cfg.models[m].name for m in table["model"]])
    return table


def parameter_table(cfg: Config, runs: dict[str, dict]) -> pd.DataFrame:
    """spec RP6, MD7, TR5: Table 5.1 (Study A) from the run manifests: parameter count, training
    time of the final model, inference time per origin, hardware."""
    rows = []
    for model, m in runs.items():
        notes, env = m["notes"], m["environment"]
        rows.append({"model": cfg.models[model].name, "family": m["family"],
                     "param_count": notes.get("param_count"),
                     "pretrained": bool(notes.get("pretrained", False)),
                     "fit_final_s": m["timings_s"].get("fit test"),
                     "fit_all_s": sum(v for k, v in m["timings_s"].items() if k.startswith("fit ")),
                     "inference_ms_per_origin": 1e3 * notes.get("inference_s_per_origin", float("nan")),
                     "gpus": ", ".join(env["hardware"]["gpus"]) or "CPU", "run_id": m["run_id"],
                     "commit": m["git"]["commit"][:7]})
    return pd.DataFrame(rows)


def sampling_tables(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """spec RP6, PL1: Table 6.3 (2-min train / validation) and Table 6.4 (test by interval),
    from sampling_fit_metrics.csv and sampling_test_metrics.csv; checks that every Study B
    model is present (PL3)."""
    from common.paths import metrics_file
    fit = io.read_table(metrics_file(cfg, "sampling_fit"), io.STUDY_B_FIT)
    test = io.read_table(metrics_file(cfg, "sampling_test"), io.STUDY_B_TEST)
    intervals = {int(k) for k in cfg.paths.data_files.study_b.test}
    missing = []
    for key, model in cfg.study_b.models.items():
        got = set(test.loc[test["model"] == key, "interval_min"])
        if got != intervals:
            missing.append(f"sampling_test_metrics.csv: {key} has intervals {sorted(got)}")
        if model.family != "baseline" and set(fit.loc[fit["model"] == key, "split"]) != {"train", "val"}:
            missing.append(f"sampling_fit_metrics.csv: {key} lacks train/val rows")
    if missing:
        raise AssertionError("The Study B metric files are incomplete (PL3):\n  " + "\n  ".join(missing))
    names = {k: m.name for k, m in cfg.study_b.models.items()}
    fit = fit.assign(name=fit["model"].map(names))
    test = test.assign(name=test["model"].map(names))
    return fit, test
