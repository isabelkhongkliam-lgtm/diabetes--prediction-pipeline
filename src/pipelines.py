"""Leakage-free model pipelines.

Every transformation that *learns* something from the data — imputation
statistics, scaling parameters, synthetic minority samples — is a step inside a
single Pipeline object. When that object is handed to a cross-validator, each
step is refitted on the training folds alone, so the test fold contributes
nothing to the values used to transform it.

This is the whole methodological point of the project. Doing it the other way
(``SimpleImputer().fit_transform(X)`` before splitting) is what produces the
suspiciously high numbers in most published Pima notebooks; ``leakage.py``
measures exactly how much.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config

# Optional dependencies. The zoo silently omits whichever is not installed.
try:  # pragma: no cover
    from xgboost import XGBClassifier

    _HAS_XGB = True
except ImportError:  # pragma: no cover
    _HAS_XGB = False

try:  # pragma: no cover
    from lightgbm import LGBMClassifier

    _HAS_LGBM = True
except ImportError:  # pragma: no cover
    _HAS_LGBM = False


@dataclass
class ModelSpec:
    """A classifier plus the hyperparameter grid searched in the inner loop."""

    name: str
    estimator: BaseEstimator
    param_grid: dict[str, list[Any]] = field(default_factory=dict)
    needs_scaling: bool = True
    note: str = ""


# ----------------------------------------------------------------- pipeline
def build_pipeline(
    estimator: BaseEstimator,
    impute: str = "median",
    scale: bool = True,
    resample: str | None = "smote",
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    """Assemble ``impute -> scale -> resample -> classifier``.

    Parameters
    ----------
    impute
        ``"median"``, ``"mean"``, ``"knn"``, or ``"none"``. Median is the
        default: the affected columns (notably Insulin) are right-skewed, so a
        mean would be dragged upward by the tail.
    scale
        Standardise features. Required for the distance- and gradient-based
        models, irrelevant for trees.
    resample
        ``"smote"``, ``"undersample"``, or ``None``. Applied to training folds
        only — imbalanced-learn's Pipeline skips samplers at predict time,
        which is precisely why it is used here instead of sklearn's Pipeline.

    Notes
    -----
    Ordering matters. SMOTE interpolates between neighbours and cannot accept
    NaN, so imputation must precede it; it also uses Euclidean distance, so
    scaling must precede it or whichever feature has the widest raw range
    (Insulin, spanning hundreds) dominates the neighbour search.
    """
    steps: list[tuple[str, Any]] = []

    impute = (impute or "none").lower()
    if impute == "median":
        steps.append(("impute", SimpleImputer(strategy="median")))
    elif impute == "mean":
        steps.append(("impute", SimpleImputer(strategy="mean")))
    elif impute == "knn":
        steps.append(("impute", KNNImputer(n_neighbors=5, weights="distance")))
    elif impute != "none":
        raise ValueError(f"Unknown impute strategy: {impute!r}")

    if scale:
        steps.append(("scale", StandardScaler()))

    resample_key = (resample or "none").lower()
    if resample_key == "smote":
        steps.append(("resample", SMOTE(random_state=random_state, k_neighbors=5)))
    elif resample_key == "undersample":
        steps.append(("resample", RandomUnderSampler(random_state=random_state)))
    elif resample_key != "none":
        raise ValueError(f"Unknown resample strategy: {resample!r}")

    steps.append(("clf", estimator))
    return Pipeline(steps)


# --------------------------------------------------------------- model zoo
def model_zoo(
    random_state: int = config.RANDOM_STATE,
    class_weight: str | None = None,
) -> dict[str, ModelSpec]:
    """Return the candidate models.

    ``class_weight="balanced"`` is the alternative to SMOTE, not a companion to
    it: applying both reweights the minority class twice and pushes the model
    toward over-prediction. ``train.py`` enforces that only one is active.
    """
    cw = class_weight
    zoo: dict[str, ModelSpec] = {
        "logistic": ModelSpec(
            name="logistic",
            estimator=LogisticRegression(
                max_iter=5000,
                solver="liblinear",
                class_weight=cw,
                random_state=random_state,
            ),
            param_grid={
                "clf__C": [0.01, 0.1, 1.0, 10.0],
                "clf__penalty": ["l1", "l2"],
            },
            needs_scaling=True,
            note="Interpretable reference model; coefficients read as log-odds.",
        ),
        "knn": ModelSpec(
            name="knn",
            estimator=KNeighborsClassifier(),
            param_grid={
                "clf__n_neighbors": [5, 11, 21, 31],
                "clf__weights": ["uniform", "distance"],
            },
            needs_scaling=True,
            note="Sensitive to scaling and to imputed values; a useful stress test.",
        ),
        "svm_rbf": ModelSpec(
            name="svm_rbf",
            estimator=SVC(
                probability=True,
                kernel="rbf",
                class_weight=cw,
                random_state=random_state,
            ),
            param_grid={
                "clf__C": [0.5, 1.0, 10.0],
                "clf__gamma": ["scale", 0.1],
            },
            needs_scaling=True,
            note="Slowest model here: probability=True refits with internal CV.",
        ),
        "random_forest": ModelSpec(
            name="random_forest",
            estimator=RandomForestClassifier(
                n_estimators=500,
                # n_jobs=1 on purpose: the cross-validation layer above is
                # already parallel, and nesting two thread pools oversubscribes
                # the CPU and runs slower than either alone.
                n_jobs=1,
                class_weight=cw,
                random_state=random_state,
            ),
            param_grid={
                "clf__max_depth": [None, 6, 12],
                "clf__min_samples_leaf": [1, 3, 8],
                "clf__max_features": ["sqrt", 0.5],
            },
            needs_scaling=False,
        ),
        "extra_trees": ModelSpec(
            name="extra_trees",
            estimator=ExtraTreesClassifier(
                n_estimators=500,
                n_jobs=1,
                class_weight=cw,
                random_state=random_state,
            ),
            param_grid={
                "clf__max_depth": [None, 8],
                "clf__min_samples_leaf": [1, 4],
            },
            needs_scaling=False,
        ),
        "hist_gb": ModelSpec(
            name="hist_gb",
            estimator=HistGradientBoostingClassifier(
                early_stopping=False,
                random_state=random_state,
            ),
            param_grid={
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_iter": [200, 400],
                "clf__max_leaf_nodes": [15, 31],
                "clf__min_samples_leaf": [10, 20],
            },
            needs_scaling=False,
            note="Usually the strongest tabular baseline; handles NaN natively too.",
        ),
        "mlp": ModelSpec(
            name="mlp",
            estimator=MLPClassifier(
                max_iter=3000,
                random_state=random_state,
            ),
            param_grid={
                "clf__hidden_layer_sizes": [(16,), (32, 16)],
                "clf__alpha": [1e-4, 1e-2],
            },
            needs_scaling=True,
            note="Included to show a small net does not beat boosting at n=768.",
        ),
    }

    if _HAS_XGB:
        zoo["xgboost"] = ModelSpec(
            name="xgboost",
            estimator=XGBClassifier(
                n_estimators=400,
                eval_metric="logloss",
                tree_method="hist",
                random_state=random_state,
            ),
            param_grid={
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 5],
                "clf__subsample": [0.8, 1.0],
                "clf__reg_lambda": [1.0, 5.0],
            },
            needs_scaling=False,
        )

    if _HAS_LGBM:
        zoo["lightgbm"] = ModelSpec(
            name="lightgbm",
            estimator=LGBMClassifier(
                n_estimators=400,
                class_weight=cw,
                random_state=random_state,
                verbose=-1,
            ),
            param_grid={
                "clf__learning_rate": [0.05, 0.1],
                "clf__num_leaves": [15, 31],
                "clf__min_child_samples": [10, 20],
            },
            needs_scaling=False,
        )

    return zoo


# A quick subset for iterating: fast to run, spans linear / tree / boosted.
FAST_SUBSET = ("logistic", "random_forest", "hist_gb")


def make_pipeline_for(
    spec: ModelSpec,
    impute: str = "median",
    resample: str | None = "smote",
    random_state: int = config.RANDOM_STATE,
) -> Pipeline:
    """Build the pipeline for one model, honouring its scaling requirement."""
    return build_pipeline(
        estimator=spec.estimator,
        impute=impute,
        # Trees are scale-invariant, but SMOTE is not: if resampling is on,
        # scale regardless so the neighbour search is not dominated by Insulin.
        scale=spec.needs_scaling or (resample or "none").lower() == "smote",
        resample=resample,
        random_state=random_state,
    )
