"""How much accuracy does preprocessing before the split invent?

The overwhelmingly common recipe in published Pima notebooks is:

    X = imputer.fit_transform(X)            # fitted on all 768 rows
    X = scaler.fit_transform(X)             # fitted on all 768 rows
    X, y = SMOTE().fit_resample(X, y)       # synthesises from all 768 rows
    ... then split, or cross-validate ...

Every one of those three lines uses information from rows that later appear in
the test fold. SMOTE is the worst offender: it creates synthetic patients by
interpolating between real neighbours, so after resampling the whole dataset, a
test-fold row can be a blend of two training-fold rows — or, worse, a training
row can be a blend involving a test row. The model is partly evaluated on
points it was built from.

This module runs the same classifiers under three protocols and reports the
difference, which turns "you should not do that" into a number with an error
bar.

    correct              every step refitted inside each training fold
    leaky_impute_scale   imputation and scaling on all rows, SMOTE inside folds
    leaky_all            all three on all rows, classifier alone inside folds

Splitting the naive protocol in two localises the damage: it separates the mild
leak from fitted imputation and scaling statistics from the severe leak from
synthesising minority samples across the split.

One caveat to state in the write-up. Under ``leaky_all`` the evaluated set is
SMOTE-balanced, so its prevalence is 50% rather than ~35%. Accuracy is
therefore not measured on the same population and its inflation mixes leakage
with a changed base rate. ROC-AUC is far less sensitive to prevalence, so treat
it as the primary comparison and read the accuracy gap as an upper bound.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from . import config
from .evaluate import compute_metrics
from .pipelines import ModelSpec, make_pipeline_for

PROTOCOLS = ("correct", "leaky_impute_scale", "leaky_all")

PROTOCOL_LABELS = {
    "correct": "All preprocessing inside training folds",
    "leaky_impute_scale": "Impute + scale on full data; SMOTE inside folds",
    "leaky_all": "Impute + scale + SMOTE on full data (the common recipe)",
}


def _cv_metrics(
    estimator,
    X: pd.DataFrame,
    y: pd.Series,
    outer_splits: int,
    outer_repeats: int,
    random_state: int,
    threshold: float = 0.5,
) -> list[dict]:
    """Plain (non-nested) repeated stratified CV at a fixed threshold.

    Hyperparameters are left at their defaults for every protocol, so the only
    thing that differs between protocols is where preprocessing happens.
    """
    cv = RepeatedStratifiedKFold(
        n_splits=outer_splits, n_repeats=outer_repeats, random_state=random_state
    )
    rows = []
    for index, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        repeat, fold = divmod(index, outer_splits)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            fitted = clone(estimator).fit(X.iloc[train_idx], y.iloc[train_idx])
            probabilities = fitted.predict_proba(X.iloc[test_idx])[:, 1]
        metrics = compute_metrics(y.iloc[test_idx], probabilities, threshold)
        rows.append(
            {
                "repeat": repeat,
                "fold": fold,
                "n_eval": len(test_idx),
                "eval_prevalence": float(y.iloc[test_idx].mean()),
                **metrics,
            }
        )
    return rows


def _prepared_full_data(
    X: pd.DataFrame,
    y: pd.Series,
    impute: str,
    apply_smote: bool,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Deliberately leaky preprocessing: fitted on every row, then returned."""
    strategy = {"median": "median", "mean": "mean"}.get(impute, "median")
    imputed = SimpleImputer(strategy=strategy).fit_transform(X)
    scaled = StandardScaler().fit_transform(imputed)

    if apply_smote:
        scaled, y_out = SMOTE(random_state=random_state, k_neighbors=5).fit_resample(
            scaled, y
        )
        y_out = pd.Series(np.asarray(y_out), name=config.TARGET)
    else:
        y_out = y.reset_index(drop=True)

    X_out = pd.DataFrame(
        np.asarray(scaled), columns=list(X.columns)
    ).reset_index(drop=True)
    return X_out, y_out


def run_leakage_experiment(
    specs: dict[str, ModelSpec],
    X: pd.DataFrame,
    y: pd.Series,
    impute: str = "median",
    outer_splits: int = config.OUTER_SPLITS,
    outer_repeats: int = config.OUTER_REPEATS,
    random_state: int = config.RANDOM_STATE,
    protocols: tuple[str, ...] = PROTOCOLS,
    verbose: bool = True,
) -> pd.DataFrame:
    """Evaluate every model under every protocol. Returns one row per fold."""
    y = y.reset_index(drop=True)
    X = X.reset_index(drop=True)

    records: list[dict] = []
    for spec in specs.values():
        for protocol in protocols:
            if protocol == "correct":
                estimator = make_pipeline_for(
                    spec, impute=impute, resample="smote", random_state=random_state
                )
                X_eval, y_eval = X, y
            elif protocol == "leaky_impute_scale":
                X_eval, y_eval = _prepared_full_data(
                    X, y, impute, apply_smote=False, random_state=random_state
                )
                estimator = ImbPipeline(
                    [
                        ("resample", SMOTE(random_state=random_state, k_neighbors=5)),
                        ("clf", clone(spec.estimator)),
                    ]
                )
            elif protocol == "leaky_all":
                X_eval, y_eval = _prepared_full_data(
                    X, y, impute, apply_smote=True, random_state=random_state
                )
                estimator = ImbPipeline([("clf", clone(spec.estimator))])
            else:
                raise ValueError(f"Unknown protocol: {protocol!r}")

            rows = _cv_metrics(
                estimator,
                X_eval,
                y_eval,
                outer_splits=outer_splits,
                outer_repeats=outer_repeats,
                random_state=random_state,
            )
            for row in rows:
                records.append({"model": spec.name, "protocol": protocol, **row})

            if verbose:
                frame = pd.DataFrame(rows)
                print(
                    f"  {spec.name:<14} {protocol:<20} "
                    f"ROC-AUC {frame['roc_auc'].mean():.3f}   "
                    f"acc {frame['accuracy'].mean():.3f}   "
                    f"(n_eval/fold {int(frame['n_eval'].mean())}, "
                    f"prevalence {frame['eval_prevalence'].mean():.1%})"
                )

    return pd.DataFrame(records)


def leakage_summary(
    results: pd.DataFrame,
    metrics: tuple[str, ...] = ("roc_auc", "pr_auc", "accuracy", "sensitivity", "specificity"),
) -> pd.DataFrame:
    """Per-model inflation for each leaky protocol, relative to ``correct``."""
    metrics = tuple(m for m in metrics if m in results.columns)
    means = results.groupby(["model", "protocol"])[list(metrics)].mean()

    rows = []
    for model in results["model"].unique():
        if ("correct") not in results[results["model"] == model]["protocol"].values:
            continue
        baseline = means.loc[(model, "correct")]
        for protocol in results["protocol"].unique():
            if protocol == "correct" or (model, protocol) not in means.index:
                continue
            inflated = means.loc[(model, protocol)]
            row = {"model": model, "protocol": protocol}
            for metric in metrics:
                row[f"{metric}_correct"] = round(float(baseline[metric]), 4)
                row[f"{metric}_leaky"] = round(float(inflated[metric]), 4)
                row[f"{metric}_inflation"] = round(
                    float(inflated[metric] - baseline[metric]), 4
                )
            rows.append(row)

    summary = pd.DataFrame(rows)
    if len(summary):
        summary = summary.sort_values(
            ["protocol", "roc_auc_inflation"], ascending=[True, False]
        )
    return summary


def headline_sentence(results: pd.DataFrame) -> str:
    """A ready-to-quote sentence for the abstract."""
    means = results.groupby("protocol")[["roc_auc", "accuracy"]].mean()
    if "correct" not in means.index or "leaky_all" not in means.index:
        return "Run the experiment with both 'correct' and 'leaky_all' protocols first."
    auc_gap = means.loc["leaky_all", "roc_auc"] - means.loc["correct", "roc_auc"]
    acc_gap = means.loc["leaky_all", "accuracy"] - means.loc["correct", "accuracy"]
    return (
        f"Averaged over models, imputing, scaling and applying SMOTE before "
        f"splitting raised apparent ROC-AUC by {auc_gap:.3f} "
        f"({means.loc['correct', 'roc_auc']:.3f} -> "
        f"{means.loc['leaky_all', 'roc_auc']:.3f}) and apparent accuracy by "
        f"{acc_gap:.3f} ({means.loc['correct', 'accuracy']:.1%} -> "
        f"{means.loc['leaky_all', 'accuracy']:.1%}), with no change to the "
        f"models themselves."
    )
