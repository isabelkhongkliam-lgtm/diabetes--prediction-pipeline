"""Command-line entry point.

    python -m src.train --stage all              # everything (slow, ~10-40 min)
    python -m src.train --stage models --fast    # 3 models, quick sanity run
    python -m src.train --stage leakage          # just the headline experiment
    python -m src.train --stage eda              # figures and tables only

Outputs land in reports/tables (CSV), reports/figures (PNG),
reports/RESULTS.md (a summary you can paste into the write-up), and
models/final_model.joblib.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write PNGs without needing a display

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, data, evaluate, explain, leakage, plots  # noqa: E402
from .pipelines import FAST_SUBSET, model_zoo  # noqa: E402


# ------------------------------------------------------------------ helpers
def resolve_models(selection: str, class_weight: str | None) -> dict:
    zoo = model_zoo(class_weight=class_weight)
    if selection == "all":
        return zoo
    if selection == "fast":
        return {name: zoo[name] for name in FAST_SUBSET if name in zoo}
    chosen = [name.strip() for name in selection.split(",") if name.strip()]
    unknown = [name for name in chosen if name not in zoo]
    if unknown:
        raise SystemExit(
            f"Unknown model(s): {unknown}\nAvailable: {sorted(zoo)}"
        )
    return {name: zoo[name] for name in chosen}


def save_table(frame: pd.DataFrame, name: str, index: bool = True) -> Path:
    config.TABLES.mkdir(parents=True, exist_ok=True)
    path = config.TABLES / name
    frame.to_csv(path, index=index)
    print(f"    saved {path.relative_to(config.ROOT)}")
    return path


# ------------------------------------------------------------------- stages
def stage_eda(X: pd.DataFrame, y: pd.Series) -> dict:
    print("\n[EDA]")
    quality = data.quality_report(X, y)
    save_table(quality, "eda_data_quality.csv")
    save_table(data.missingness_report(X), "eda_missingness.csv")

    mnar = data.missingness_vs_outcome(X, y)
    if len(mnar):
        save_table(mnar, "eda_missingness_vs_outcome.csv")

    grouped = X.groupby(y).agg(["mean", "median", "std"]).T
    grouped.columns = [f"outcome_{c}" for c in grouped.columns]
    save_table(grouped, "eda_feature_by_outcome.csv")

    plots.plot_class_balance(y)
    plots.plot_missingness(X)
    plots.plot_feature_distributions(X, y)
    plots.plot_correlation(X)
    print(f"    figures -> {config.FIGURES.relative_to(config.ROOT)}")

    duplicates = int(X.duplicated().sum())
    return {
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "prevalence": float(y.mean()),
        "complete_rows": int(X.notna().all(axis=1).sum()),
        "duplicate_rows": duplicates,
        "missing_cells": int(X.isna().sum().sum()),
        "worst_missing_feature": str(quality["missing_pct"].idxmax()),
        "worst_missing_pct": float(quality["missing_pct"].max()),
    }


def stage_models(X: pd.DataFrame, y: pd.Series, args) -> dict:
    print("\n[MODEL COMPARISON] nested CV, preprocessing confined to training folds")
    specs = resolve_models(args.models, args.class_weight)
    print(f"    models: {', '.join(specs)}")
    print(
        f"    outer {args.outer_splits}x{args.outer_repeats} folds, "
        f"inner {args.inner_splits}, tuning={'on' if args.tune else 'off'}, "
        f"threshold={args.threshold}"
    )

    per_fold, predictions = evaluate.evaluate_many(
        specs,
        X,
        y,
        impute=args.impute,
        resample=args.resample,
        tune=args.tune,
        outer_splits=args.outer_splits,
        outer_repeats=args.outer_repeats,
        inner_splits=args.inner_splits,
        threshold_strategy=args.threshold,
        random_state=args.seed,
        n_jobs=args.n_jobs,
    )

    save_table(per_fold, "models_per_fold.csv", index=False)
    table = evaluate.summary_table(per_fold)
    save_table(table, "models_summary.csv")
    print("\n" + table.to_string())

    plots.plot_model_comparison(per_fold)
    plots.plot_metric_spread(per_fold, "roc_auc")
    plots.plot_roc_pr(predictions)
    plots.plot_calibration(predictions)

    best = evaluate.best_model_name(per_fold, "pr_auc")
    best_rows = per_fold[per_fold["model"] == best]
    best_predictions = plots.first_repeat(predictions)
    best_predictions = best_predictions[best_predictions["model"] == best]
    median_threshold = float(best_rows["threshold"].median())
    plots.plot_confusion(
        best_predictions["y_true"],
        (best_predictions["y_prob"] >= median_threshold).astype(int),
        title=f"{best} — held-out folds at threshold {median_threshold:.2f}",
    )

    return {
        "models_compared": list(specs),
        "best_model": best,
        "best_roc_auc": float(best_rows["roc_auc"].mean()),
        "best_roc_auc_sd": float(best_rows["roc_auc"].std()),
        "best_pr_auc": float(best_rows["pr_auc"].mean()),
        "best_sensitivity": float(best_rows["sensitivity"].mean()),
        "best_specificity": float(best_rows["specificity"].mean()),
        "best_accuracy": float(best_rows["accuracy"].mean()),
        "best_brier": float(best_rows["brier"].mean()),
        "median_threshold": median_threshold,
        "summary_table": table,
    }


def stage_leakage(X: pd.DataFrame, y: pd.Series, args) -> dict:
    print("\n[LEAKAGE EXPERIMENT] same models, three preprocessing protocols")
    specs = resolve_models(args.models, args.class_weight)
    results = leakage.run_leakage_experiment(
        specs,
        X,
        y,
        impute=args.impute,
        outer_splits=args.outer_splits,
        outer_repeats=args.outer_repeats,
        random_state=args.seed,
    )
    save_table(results, "leakage_per_fold.csv", index=False)

    summary = leakage.leakage_summary(results)
    save_table(summary, "leakage_summary.csv", index=False)

    for metric in ("roc_auc", "accuracy"):
        plots.plot_leakage_comparison(
            results[results["protocol"].isin(["leaky_all", "correct"])], metric
        )

    sentence = leakage.headline_sentence(results)
    print("\n    " + sentence)
    return {
        "leakage_summary": summary,
        "leakage_headline": sentence,
        "leakage_by_protocol": results.groupby("protocol")[
            ["roc_auc", "pr_auc", "accuracy", "sensitivity", "specificity"]
        ].mean(),
    }


def stage_explain(X: pd.DataFrame, y: pd.Series, args, best_model: str) -> dict:
    print(f"\n[EXPLAIN] {best_model}")
    zoo = model_zoo(class_weight=args.class_weight)
    spec = zoo[best_model]

    permutation = explain.cv_permutation_importance(
        spec, X, y, impute=args.impute, resample=args.resample, random_state=args.seed
    )
    save_table(permutation, "explain_permutation_importance.csv")
    print(permutation.round(4).to_string())

    odds = explain.logistic_odds_ratios(
        X, y, impute=args.impute, resample=args.resample, random_state=args.seed
    )
    save_table(odds, "explain_logistic_odds_ratios.csv")
    print("\n    Logistic odds ratios (per SD):")
    print(odds.round(3).to_string())

    shap_report = explain.shap_analysis(
        spec, X, y, impute=args.impute, resample=args.resample, random_state=args.seed
    )
    if shap_report is not None:
        save_table(shap_report, "explain_shap_importance.csv")

    comparison = explain.compare_views(permutation, odds, shap_report)
    save_table(comparison, "explain_rank_comparison.csv")

    return {
        "top_features": list(permutation.index[:5]),
        "permutation": permutation,
        "odds": odds,
        "rank_comparison": comparison,
    }


def fit_final_model(X: pd.DataFrame, y: pd.Series, args, best_model: str) -> dict:
    """Refit the winner on all rows and persist it with its threshold.

    The saved threshold comes from cross-validated predictions, not from the
    fitted model's own training scores.
    """
    print(f"\n[FINAL MODEL] refitting {best_model} on all {len(X)} rows")
    import joblib
    from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
    from sklearn.base import clone

    zoo = model_zoo(class_weight=args.class_weight)
    spec = zoo[best_model]
    from .pipelines import make_pipeline_for

    pipeline = make_pipeline_for(
        spec, impute=args.impute, resample=args.resample, random_state=args.seed
    )
    inner = StratifiedKFold(n_splits=args.inner_splits, shuffle=True, random_state=args.seed)

    if args.tune and spec.param_grid:
        search = GridSearchCV(
            pipeline, spec.param_grid, scoring="average_precision",
            cv=inner, n_jobs=args.n_jobs, refit=True,
        )
        search.fit(X, y)
        fitted, params = search.best_estimator_, search.best_params_
    else:
        fitted, params = clone(pipeline).fit(X, y), {}

    oof = cross_val_predict(
        clone(fitted), X, y, cv=inner, method="predict_proba", n_jobs=args.n_jobs
    )[:, 1]
    threshold = evaluate.choose_threshold(y, oof, strategy=args.threshold)
    oof_metrics = evaluate.compute_metrics(y, oof, threshold)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    destination = config.MODELS_DIR / "final_model.joblib"
    joblib.dump(
        {
            "pipeline": fitted,
            "threshold": threshold,
            "features": list(X.columns),
            "zero_as_missing": config.ZERO_AS_MISSING,
            "model_name": best_model,
            "best_params": params,
            "oof_metrics": oof_metrics,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "sklearn_note": "Inputs must have impossible zeros converted to NaN first; see src/data.load_pima.",
        },
        destination,
    )
    print(f"    saved {destination.relative_to(config.ROOT)} (threshold {threshold:.3f})")
    return {"final_params": params, "final_threshold": threshold, "oof_metrics": oof_metrics}


# ------------------------------------------------------------------- report
def write_results(context: dict, args) -> Path:
    """Assemble reports/RESULTS.md from whatever stages ran."""
    lines: list[str] = []
    add = lines.append

    add("# Results")
    add("")
    add(
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · "
        f"Python {platform.python_version()} · seed {args.seed}"
    )
    add("")
    add(
        f"Configuration: impute=`{args.impute}`, resample=`{args.resample}`, "
        f"class_weight=`{args.class_weight}`, threshold=`{args.threshold}`, "
        f"outer {args.outer_splits}x{args.outer_repeats}, inner {args.inner_splits}, "
        f"tuning {'on' if args.tune else 'off'}."
    )
    add("")

    if "eda" in context:
        eda = context["eda"]
        add("## Dataset")
        add("")
        add(
            f"{eda['n_rows']} patients, {eda['n_features']} features, "
            f"{eda['prevalence']:.1%} positive. After recoding biologically "
            f"impossible zeros as missing, {eda['missing_cells']} cells are "
            f"missing and only {eda['complete_rows']} of {eda['n_rows']} rows "
            f"({eda['complete_rows'] / eda['n_rows']:.1%}) are complete. The "
            f"worst-affected feature is {eda['worst_missing_feature']} at "
            f"{eda['worst_missing_pct']:.1f}% missing. "
            + (
                f"There are {eda['duplicate_rows']} duplicated feature rows, "
                "which should be checked before reporting, since a duplicate "
                "spanning a split leaks."
                if eda["duplicate_rows"]
                else "No duplicated feature rows."
            )
        )
        add("")

    if "models" in context:
        models = context["models"]
        add("## Model comparison")
        add("")
        add(
            f"Best by PR-AUC: **{models['best_model']}** — ROC-AUC "
            f"{models['best_roc_auc']:.3f} (SD {models['best_roc_auc_sd']:.3f} "
            f"across outer folds), PR-AUC {models['best_pr_auc']:.3f}, "
            f"sensitivity {models['best_sensitivity']:.3f}, specificity "
            f"{models['best_specificity']:.3f}, accuracy "
            f"{models['best_accuracy']:.3f}, Brier {models['best_brier']:.3f} "
            f"at an operating threshold of {models['median_threshold']:.2f}."
        )
        add("")
        add("Every figure below is computed on held-out folds.")
        add("")
        add(models["summary_table"].to_markdown())
        add("")

    if "leakage" in context:
        leak = context["leakage"]
        add("## Preprocessing leakage")
        add("")
        add(leak["leakage_headline"])
        add("")
        add("Mean over all models and folds, by protocol:")
        add("")
        add(leak["leakage_by_protocol"].round(4).to_markdown())
        add("")
        add(
            "Note that under `leaky_all` the evaluated set is SMOTE-balanced, so "
            "its prevalence is 50% rather than the true ~35%. The accuracy gap "
            "therefore mixes leakage with a changed base rate and should be read "
            "as an upper bound; the ROC-AUC gap is the cleaner comparison."
        )
        add("")

    if "explain" in context:
        add("## Feature importance")
        add("")
        add(
            "Top features by cross-validated permutation importance: "
            + ", ".join(context["explain"]["top_features"])
            + "."
        )
        add("")
        add(context["explain"]["permutation"].round(4).to_markdown())
        add("")
        add("Logistic odds ratios, per standard deviation:")
        add("")
        add(context["explain"]["odds"].round(3).to_markdown())
        add("")

    add("## Limitations")
    add("")
    add(
        "The dataset is 768 women of Pima heritage aged 21 and over, so nothing "
        "here transfers to men, to children, or to other populations without "
        "external validation. Roughly half the insulin values and a third of the "
        "skin-thickness values are absent, and imputing them fabricates "
        "plausible numbers rather than recovering real ones. Because repeated "
        "k-fold reuses the same rows across partitions, the reported standard "
        "deviations describe fold-to-fold variability and are not confidence "
        "intervals. Finally, this is a cross-sectional association model, not a "
        "causal or prognostic one: it cannot say that changing a feature would "
        "change a patient's risk."
    )
    add("")

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n    wrote {path.relative_to(config.ROOT)}")
    return path


# --------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diabetes prediction — leakage-free training and evaluation.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--stage",
        default="all",
        choices=["all", "eda", "models", "leakage", "explain"],
        help="Which part of the analysis to run.",
    )
    parser.add_argument("--data", default=None, help="Path to the CSV (default: search data/raw).")
    parser.add_argument(
        "--models", default="all",
        help="'all', 'fast', or a comma-separated list (e.g. logistic,hist_gb).",
    )
    parser.add_argument("--fast", action="store_true", help="Shorthand for --models fast --outer-repeats 2.")
    parser.add_argument("--impute", default="median", choices=["median", "mean", "knn", "none"])
    parser.add_argument("--resample", default="smote", choices=["smote", "undersample", "none"])
    parser.add_argument(
        "--class-weight", default="none", choices=["none", "balanced"],
        help="Alternative to resampling; cannot be combined with it.",
    )
    parser.add_argument(
        "--threshold", default="youden",
        choices=["youden", "target_sensitivity", "f1", "default"],
        help="How each fold picks its operating point, using training data only.",
    )
    parser.add_argument("--outer-splits", type=int, default=config.OUTER_SPLITS)
    parser.add_argument("--outer-repeats", type=int, default=config.OUTER_REPEATS)
    parser.add_argument("--inner-splits", type=int, default=config.INNER_SPLITS)
    parser.add_argument("--no-tune", dest="tune", action="store_false", help="Skip the inner hyperparameter search.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--no-final-model", dest="final_model", action="store_false")
    parser.set_defaults(tune=True, final_model=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.fast:
        args.models = "fast"
        args.outer_repeats = min(args.outer_repeats, 2)

    resample = None if args.resample == "none" else args.resample
    if args.class_weight == "none":
        args.class_weight = None
    if resample and args.class_weight:
        raise SystemExit(
            "--resample and --class-weight both reweight the minority class; "
            "combining them over-corrects. Pick one (e.g. --resample none "
            "--class-weight balanced)."
        )
    args.resample = resample
    args.impute = None if args.impute == "none" else args.impute

    config.ensure_dirs()
    started = time.perf_counter()

    print("=" * 72)
    print("Diabetes prediction — Pima Indians Diabetes Database")
    print("=" * 72)
    X, y = data.load_pima(args.data)

    context: dict = {}
    if args.stage in ("all", "eda"):
        context["eda"] = stage_eda(X, y)
    if args.stage in ("all", "models"):
        context["models"] = stage_models(X, y, args)
    if args.stage in ("all", "leakage"):
        context["leakage"] = stage_leakage(X, y, args)
    if args.stage in ("all", "explain"):
        best = context.get("models", {}).get("best_model", "hist_gb")
        zoo = model_zoo(class_weight=args.class_weight)
        if best not in zoo:
            best = "random_forest" if "random_forest" in zoo else next(iter(zoo))
        context["explain"] = stage_explain(X, y, args, best)
        if args.final_model:
            context["final"] = fit_final_model(X, y, args, best)

    write_results(context, args)

    metadata = {
        "args": {k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v)
                 for k, v in vars(args).items()},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (config.REPORTS / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print(f"\nDone in {metadata['elapsed_seconds']}s.")
    print(f"Tables  -> {config.TABLES}")
    print(f"Figures -> {config.FIGURES}")
    print(f"Report  -> {config.REPORTS / 'RESULTS.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
