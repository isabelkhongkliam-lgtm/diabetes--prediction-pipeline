"""Honest evaluation: nested cross-validation with screening-relevant metrics.

Three choices here are deliberate and worth defending in the write-up.

1. **Nested cross-validation.** Hyperparameters are chosen by an inner loop run
   on the training folds only. Tuning on the same data used to report scores
   turns the reported number into a best-of-N maximum, which is optimistically
   biased by a few points on a dataset this small.

2. **Repeated outer folds.** A single 5-fold split of 768 rows gives test folds
   of ~154 patients, so fold-to-fold variation is large. Repeating the split
   five times with different partitions makes the spread visible instead of
   letting one lucky split stand as "the" accuracy.

3. **The operating threshold is chosen inside the training folds.** Picking the
   threshold that maximises accuracy on the test fold is leakage of exactly the
   kind this project is about, just at the last step. Here each outer fold
   derives its threshold from out-of-fold predictions on its own training data,
   then applies it, unchanged, to the held-out fold.

Accuracy is reported but should not be the headline. At 35% prevalence a model
that predicts "no diabetes" for everyone scores 65%; and in screening, a missed
case and a false alarm are not equal costs. PR-AUC, sensitivity at fixed
specificity, and calibration carry the real information.
"""

from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)

from . import config
from .pipelines import ModelSpec, make_pipeline_for

# Metrics summarised across folds, in reporting order.
METRIC_COLUMNS = [
    "roc_auc",
    "pr_auc",
    "brier",
    "sensitivity",
    "specificity",
    "precision",
    "npv",
    "f1",
    "balanced_accuracy",
    "accuracy",
    "mcc",
    "sens_at_target_spec",
    "spec_at_target_sens",
]


# ------------------------------------------------------------ point metrics
def sensitivity_at_specificity(
    y_true, y_prob, target_specificity: float = config.TARGET_SPECIFICITY
) -> float:
    """Best achievable sensitivity while holding specificity at or above target."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    feasible = fpr <= (1.0 - target_specificity)
    return float(np.max(tpr[feasible])) if feasible.any() else float("nan")


def specificity_at_sensitivity(
    y_true, y_prob, target_sensitivity: float = config.TARGET_SENSITIVITY
) -> float:
    """Best achievable specificity while holding sensitivity at or above target."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    feasible = tpr >= target_sensitivity
    return float(np.max(1.0 - fpr[feasible])) if feasible.any() else float("nan")


def choose_threshold(
    y_true,
    y_prob,
    strategy: str = "youden",
    target_sensitivity: float = config.TARGET_SENSITIVITY,
) -> float:
    """Pick an operating threshold. Must only ever see training-fold data.

    ``youden`` maximises sensitivity + specificity - 1, the standard
    prevalence-independent choice. ``target_sensitivity`` instead fixes
    sensitivity at the configured screening floor and takes the best
    specificity available there — the right call if the deployment context is
    "do not miss cases". ``default`` keeps 0.5, which is only defensible when
    probabilities are calibrated and classes balanced.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)

    if strategy == "default":
        return 0.5

    if strategy == "youden":
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        chosen = thresholds[int(np.argmax(tpr - fpr))]
    elif strategy == "target_sensitivity":
        fpr, tpr, thresholds = roc_curve(y_true, y_prob)
        feasible = tpr >= target_sensitivity
        if feasible.any():
            # Among thresholds meeting the sensitivity floor, take the one with
            # the fewest false positives.
            chosen = thresholds[feasible][int(np.argmin(fpr[feasible]))]
        else:
            chosen = thresholds[int(np.argmax(tpr))]
    elif strategy == "f1":
        precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
        if len(thresholds) == 0:
            return 0.5
        # precision_recall_curve returns one more point than thresholds.
        denominator = np.clip(precision[:-1] + recall[:-1], 1e-12, None)
        f1_values = 2 * precision[:-1] * recall[:-1] / denominator
        chosen = thresholds[int(np.argmax(f1_values))]
    else:
        raise ValueError(f"Unknown threshold strategy: {strategy!r}")

    if not np.isfinite(chosen):
        return 0.5
    return float(np.clip(chosen, 1e-6, 1 - 1e-6))


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict[str, float]:
    """All reported metrics for one set of predictions."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    both_classes = len(np.unique(y_true)) == 2

    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both_classes else np.nan,
        "pr_auc": (
            float(average_precision_score(y_true, y_prob)) if both_classes else np.nan
        ),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else np.nan,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "npv": float(tn / (tn + fn)) if (tn + fn) else np.nan,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if both_classes else np.nan,
        "sens_at_target_spec": (
            sensitivity_at_specificity(y_true, y_prob) if both_classes else np.nan
        ),
        "spec_at_target_sens": (
            specificity_at_sensitivity(y_true, y_prob) if both_classes else np.nan
        ),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


# --------------------------------------------------------------- nested CV
def evaluate_model(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    impute: str = "median",
    resample: str | None = "smote",
    tune: bool = True,
    outer_splits: int = config.OUTER_SPLITS,
    outer_repeats: int = config.OUTER_REPEATS,
    inner_splits: int = config.INNER_SPLITS,
    threshold_strategy: str = "youden",
    scoring: str = "average_precision",
    random_state: int = config.RANDOM_STATE,
    n_jobs: int = -1,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run nested CV for one model.

    Returns
    -------
    per_fold : one row per outer fold, with every metric and the chosen
        hyperparameters.
    predictions : long-form held-out probabilities, for pooled ROC / PR /
        calibration curves.
    """
    pipeline = make_pipeline_for(spec, impute=impute, resample=resample,
                                random_state=random_state)
    outer = RepeatedStratifiedKFold(
        n_splits=outer_splits, n_repeats=outer_repeats, random_state=random_state
    )

    fold_rows: list[dict] = []
    prediction_frames: list[pd.DataFrame] = []
    started = time.perf_counter()

    for index, (train_idx, test_idx) in enumerate(outer.split(X, y)):
        repeat, fold = divmod(index, outer_splits)
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        inner = StratifiedKFold(
            n_splits=inner_splits, shuffle=True, random_state=random_state + index
        )

        with warnings.catch_warnings():
            # Small folds plus SMOTE make convergence chatter routine and loud.
            warnings.simplefilter("ignore", category=ConvergenceWarning)

            if tune and spec.param_grid:
                search = GridSearchCV(
                    clone(pipeline),
                    spec.param_grid,
                    scoring=scoring,
                    cv=inner,
                    n_jobs=n_jobs,
                    refit=True,
                )
                search.fit(X_train, y_train)
                fitted = search.best_estimator_
                chosen_params = {
                    key.replace("clf__", ""): value
                    for key, value in search.best_params_.items()
                }
            else:
                fitted = clone(pipeline).fit(X_train, y_train)
                chosen_params = {}

            # Threshold from training-fold out-of-fold predictions only.
            # clone() strips the fit but keeps the selected hyperparameters.
            oof_train_prob = cross_val_predict(
                clone(fitted),
                X_train,
                y_train,
                cv=inner,
                method="predict_proba",
                n_jobs=n_jobs,
            )[:, 1]

        threshold = choose_threshold(
            y_train, oof_train_prob, strategy=threshold_strategy
        )
        test_prob = fitted.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test, test_prob, threshold)
        metrics_at_half = compute_metrics(y_test, test_prob, 0.5)

        fold_rows.append(
            {
                "model": spec.name,
                "repeat": repeat,
                "fold": fold,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                **metrics,
                "accuracy_at_0.5": metrics_at_half["accuracy"],
                "sensitivity_at_0.5": metrics_at_half["sensitivity"],
                "params": str(chosen_params) if chosen_params else "",
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "model": spec.name,
                    "repeat": repeat,
                    "fold": fold,
                    "row_index": test_idx,
                    "y_true": y_test.to_numpy(),
                    "y_prob": test_prob,
                }
            )
        )

    per_fold = pd.DataFrame(fold_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)

    if verbose:
        elapsed = time.perf_counter() - started
        print(
            f"  {spec.name:<14} "
            f"ROC-AUC {per_fold['roc_auc'].mean():.3f} +/- {per_fold['roc_auc'].std():.3f}   "
            f"PR-AUC {per_fold['pr_auc'].mean():.3f}   "
            f"sens {per_fold['sensitivity'].mean():.3f}   "
            f"spec {per_fold['specificity'].mean():.3f}   "
            f"[{elapsed:.1f}s]"
        )

    return per_fold, predictions


def evaluate_many(
    specs: dict[str, ModelSpec],
    X: pd.DataFrame,
    y: pd.Series,
    **kwargs,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run :func:`evaluate_model` over several models and concatenate."""
    fold_frames, prediction_frames = [], []
    for spec in specs.values():
        per_fold, predictions = evaluate_model(spec, X, y, **kwargs)
        fold_frames.append(per_fold)
        prediction_frames.append(predictions)
    return (
        pd.concat(fold_frames, ignore_index=True),
        pd.concat(prediction_frames, ignore_index=True),
    )


# ---------------------------------------------------------------- summaries
def summarise(per_fold: pd.DataFrame, sort_by: str = "pr_auc") -> pd.DataFrame:
    """Mean and standard deviation of each metric per model.

    The standard deviation is across outer folds. Because repeated k-fold
    reuses the same rows in different partitions, these folds are not
    independent, so the spread is a description of fold-to-fold variability and
    not a valid confidence interval. Say so in the report rather than quoting
    it as one.
    """
    available = [c for c in METRIC_COLUMNS if c in per_fold.columns]
    grouped = per_fold.groupby("model")[available]
    summary = pd.concat(
        {"mean": grouped.mean(), "std": grouped.std()}, axis=1
    ).swaplevel(axis=1)
    summary = summary.sort_index(axis=1, level=0)
    summary["n_folds"] = per_fold.groupby("model").size()
    return summary.sort_values((sort_by, "mean"), ascending=False)


def summary_table(per_fold: pd.DataFrame, sort_by: str = "pr_auc") -> pd.DataFrame:
    """Human-readable 'mean +/- sd' table, ready to paste into the report."""
    available = [c for c in METRIC_COLUMNS if c in per_fold.columns]
    grouped = per_fold.groupby("model")[available]
    means, stds = grouped.mean(), grouped.std()
    table = pd.DataFrame(
        {
            column: [
                f"{means.loc[model, column]:.3f} +/- {stds.loc[model, column]:.3f}"
                for model in means.index
            ]
            for column in available
        },
        index=means.index,
    )
    return table.loc[means.sort_values(sort_by, ascending=False).index]


def best_model_name(per_fold: pd.DataFrame, metric: str = "pr_auc") -> str:
    """The model with the highest mean value of ``metric``."""
    return str(per_fold.groupby("model")[metric].mean().idxmax())
