"""Which features drive the predictions, and do the models agree with clinic?

Three views, deliberately overlapping:

* **Cross-validated permutation importance** — model-agnostic and always
  available. Computed on held-out folds, never on training data: permuting a
  feature and re-scoring on data the model has memorised understates the
  importance of everything.
* **SHAP** — per-patient attributions, so a single prediction can be explained.
  Optional dependency; skipped with a message if shap is absent.
* **Logistic odds ratios** — the sanity check. If the boosted model's top
  features and the logistic model's significant coefficients disagree sharply,
  one of them is fitting noise, and at n=768 that is worth knowing.

Odds ratios are reported per standard deviation, not per raw unit, because the
pipeline standardises features before fitting. "OR 2.1 per SD of glucose" is the
correct reading; "per mg/dL" is not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from . import config
from .pipelines import ModelSpec, make_pipeline_for


def transform_features(fitted_pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Push X through every fitted step except the classifier.

    Samplers such as SMOTE have no ``transform`` and are skipped, which is
    correct: they only ever act at fit time.
    """
    values = X
    for name, step in fitted_pipeline.steps[:-1]:
        if hasattr(step, "transform"):
            values = step.transform(values)
    return pd.DataFrame(np.asarray(values), columns=list(X.columns), index=X.index)


# ------------------------------------------------------- permutation importance
def cv_permutation_importance(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    impute: str = "median",
    resample: str | None = "smote",
    n_splits: int = 5,
    n_repeats: int = 10,
    scoring: str = "average_precision",
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Permutation importance averaged over held-out folds."""
    pipeline = make_pipeline_for(spec, impute=impute, resample=resample,
                                random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    per_fold = []
    for train_idx, test_idx in cv.split(X, y):
        fitted = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
        result = permutation_importance(
            fitted,
            X.iloc[test_idx],
            y.iloc[test_idx],
            scoring=scoring,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=1,
        )
        per_fold.append(pd.Series(result.importances_mean, index=X.columns))

    stacked = pd.concat(per_fold, axis=1)
    report = pd.DataFrame(
        {
            "importance_mean": stacked.mean(axis=1),
            "importance_sd": stacked.std(axis=1),
            "folds_positive": (stacked > 0).sum(axis=1),
        }
    ).sort_values("importance_mean", ascending=False)
    report.index.name = "feature"
    return report


# ----------------------------------------------------------------- odds ratios
def logistic_odds_ratios(
    X: pd.DataFrame,
    y: pd.Series,
    impute: str = "median",
    resample: str | None = "smote",
    C: float = 1.0,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """L2 logistic odds ratios per standard deviation, fitted on all rows.

    Fitting on everything is appropriate here: this is a description of the
    final model, not a performance estimate.
    """
    from sklearn.linear_model import LogisticRegression

    spec = ModelSpec(
        name="logistic_final",
        estimator=LogisticRegression(
            max_iter=5000, solver="liblinear", C=C, random_state=random_state
        ),
        needs_scaling=True,
    )
    pipeline = make_pipeline_for(spec, impute=impute, resample=resample,
                                random_state=random_state)
    fitted = pipeline.fit(X, y)
    coefficients = fitted.named_steps["clf"].coef_.ravel()

    report = pd.DataFrame(
        {
            "coefficient_log_odds": coefficients,
            "odds_ratio_per_sd": np.exp(coefficients),
        },
        index=list(X.columns),
    )
    report["direction"] = np.where(
        report["coefficient_log_odds"] > 0, "increases risk", "decreases risk"
    )
    report.index.name = "feature"
    return report.sort_values("coefficient_log_odds", key=abs, ascending=False)


# ----------------------------------------------------------------------- SHAP
def shap_analysis(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    impute: str = "median",
    resample: str | None = "smote",
    max_background: int = 200,
    random_state: int = config.RANDOM_STATE,
    figure_dir: Path | None = None,
) -> pd.DataFrame | None:
    """Global SHAP importances plus beeswarm and one local waterfall figure.

    Returns ``None`` if shap is not installed.
    """
    try:
        import shap
    except ImportError:
        print("  shap not installed — skipping (pip install shap)")
        return None

    import matplotlib
    import matplotlib.pyplot as plt

    figure_dir = Path(figure_dir) if figure_dir else config.FIGURES
    figure_dir.mkdir(parents=True, exist_ok=True)

    pipeline = make_pipeline_for(spec, impute=impute, resample=resample,
                                random_state=random_state)
    fitted = pipeline.fit(X, y)
    classifier = fitted.named_steps["clf"]
    X_transformed = transform_features(fitted, X)

    try:
        explainer = shap.TreeExplainer(classifier)
        raw = explainer.shap_values(X_transformed)
    except Exception:  # not a tree model, or an unsupported tree variant
        background = shap.maskers.Independent(
            X_transformed, max_samples=min(max_background, len(X_transformed))
        )
        explainer = shap.Explainer(classifier.predict_proba, background)
        raw = explainer(X_transformed).values

    values = np.asarray(raw[1] if isinstance(raw, list) else raw)
    if values.ndim == 3:  # (n_samples, n_features, n_classes)
        values = values[..., 1]

    report = pd.DataFrame(
        {
            "mean_abs_shap": np.abs(values).mean(axis=0),
            "mean_shap": values.mean(axis=0),
        },
        index=list(X.columns),
    ).sort_values("mean_abs_shap", ascending=False)
    report.index.name = "feature"

    matplotlib.rcParams.update({"figure.autolayout": False})

    shap.summary_plot(values, X_transformed, show=False, plot_size=(8, 5))
    plt.title(f"SHAP beeswarm — {spec.name}")
    plt.savefig(figure_dir / "11_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    shap.summary_plot(
        values, X_transformed, plot_type="bar", show=False, plot_size=(8, 5)
    )
    plt.title(f"Mean |SHAP| — {spec.name}")
    plt.savefig(figure_dir / "12_shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # One local explanation: the patient the model considers highest-risk.
    probabilities = fitted.predict_proba(X)[:, 1]
    index = int(np.argmax(probabilities))
    base = explainer.expected_value
    if isinstance(base, (list, np.ndarray)):
        base = np.asarray(base).ravel()
        base = float(base[1] if base.size > 1 else base[0])
    try:
        shap.plots.waterfall(
            shap.Explanation(
                values=values[index],
                base_values=base,
                data=X_transformed.iloc[index].to_numpy(),
                feature_names=list(X.columns),
            ),
            show=False,
        )
        plt.title(f"Highest-risk patient (row {index}, p={probabilities[index]:.2f})")
        plt.savefig(figure_dir / "13_shap_waterfall.png", dpi=150, bbox_inches="tight")
    except Exception as error:  # waterfall is fussy across shap versions
        print(f"  waterfall plot skipped: {error}")
    finally:
        plt.close("all")

    return report


def compare_views(
    permutation: pd.DataFrame,
    odds: pd.DataFrame,
    shap_report: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rank each feature under every available method, to expose disagreement."""
    ranks = pd.DataFrame(index=permutation.index)
    ranks["rank_permutation"] = permutation["importance_mean"].rank(ascending=False)
    ranks["rank_logistic"] = (
        odds["coefficient_log_odds"].abs().reindex(ranks.index).rank(ascending=False)
    )
    if shap_report is not None:
        ranks["rank_shap"] = (
            shap_report["mean_abs_shap"].reindex(ranks.index).rank(ascending=False)
        )
    ranks["rank_spread"] = ranks.max(axis=1) - ranks.min(axis=1)
    return ranks.sort_values("rank_permutation")
