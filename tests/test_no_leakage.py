"""Tests that the pipeline does not contaminate held-out data.

Run either way:

    python tests/test_no_leakage.py     # standalone, prints a pass/fail summary
    pytest tests/test_no_leakage.py     # if you have pytest

These are the tests worth keeping. A model that scores well is not evidence of
anything if the evaluation was leaky, so the properties asserted here are more
load-bearing than any accuracy number in the report.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src import config  # noqa: E402
from src.data import load_pima  # noqa: E402
from src.evaluate import choose_threshold, compute_metrics  # noqa: E402
from src.pipelines import build_pipeline, model_zoo  # noqa: E402
from tests.make_synthetic import make_synthetic  # noqa: E402


class RowCountingClassifier(ClassifierMixin, BaseEstimator):
    """A stub that records how many rows it was handed at fit and predict time."""

    def fit(self, X, y):
        self.n_fit_rows_ = len(X)
        self.classes_ = np.unique(y)
        self.fit_class_counts_ = tuple(int((np.asarray(y) == c).sum()) for c in self.classes_)
        return self

    def predict_proba(self, X):
        self.n_predict_rows_ = len(X)
        return np.column_stack([np.full(len(X), 0.5), np.full(len(X), 0.5)])

    def predict(self, X):
        return np.zeros(len(X), dtype=int)


def _dataset(n: int = 200, seed: int = 1) -> tuple[pd.DataFrame, pd.Series]:
    frame = make_synthetic(n=n, seed=seed)
    y = frame[config.TARGET].astype(int)
    X = frame[config.FEATURES].astype(float)
    for column in config.ZERO_AS_MISSING:
        X.loc[X[column] == 0, column] = np.nan
    return X.reset_index(drop=True), y.reset_index(drop=True)


# --------------------------------------------------------------------- tests
def test_imputer_is_fitted_on_training_rows_only():
    """The imputation value must come from training rows, not the whole dataset."""
    X, y = _dataset(n=200, seed=2)

    # Force a divergence: give the held-out tail extreme, non-missing Glucose so
    # the full-data median is far from the training-fold median.
    X = X.copy()
    X.loc[160:, "Glucose"] = 199.0
    X.loc[0:9, "Glucose"] = np.nan

    train_idx = np.arange(0, 160)
    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000), impute="median", scale=False, resample=None
    )
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])

    position = list(X.columns).index("Glucose")
    fitted_value = float(pipeline.named_steps["impute"].statistics_[position])
    train_median = float(X.iloc[train_idx]["Glucose"].median())
    full_median = float(X["Glucose"].median())

    assert math.isclose(fitted_value, train_median, rel_tol=1e-9), (
        f"imputer used {fitted_value}, expected the training median {train_median}"
    )
    assert not math.isclose(fitted_value, full_median, rel_tol=1e-9), (
        "training and full-data medians coincide, so this test proves nothing — "
        "adjust the fixture"
    )


def test_scaler_is_fitted_on_training_rows_only():
    """Same argument for the scaling parameters."""
    X, y = _dataset(n=200, seed=3)
    train_idx = np.arange(0, 150)

    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000), impute="median", scale=True, resample=None
    )
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])

    scaler_mean = pipeline.named_steps["scale"].mean_
    position = list(X.columns).index("Age")
    train_mean = float(X.iloc[train_idx]["Age"].mean())
    full_mean = float(X["Age"].mean())

    assert math.isclose(float(scaler_mean[position]), train_mean, rel_tol=1e-6)
    assert not math.isclose(train_mean, full_mean, rel_tol=1e-6), (
        "fixture problem: training and full means are identical"
    )


def test_resampling_touches_training_data_only():
    """SMOTE must enlarge the training set and leave the test set untouched."""
    X, y = _dataset(n=300, seed=4)
    train_idx, test_idx = np.arange(0, 240), np.arange(240, 300)

    stub = RowCountingClassifier()
    pipeline = build_pipeline(stub, impute="median", scale=True, resample="smote")
    pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
    fitted_stub = pipeline.named_steps["clf"]

    assert fitted_stub.n_fit_rows_ > len(train_idx), (
        "SMOTE did not add synthetic rows to the training data"
    )
    assert len(set(fitted_stub.fit_class_counts_)) == 1, (
        f"classes should be balanced after SMOTE, got {fitted_stub.fit_class_counts_}"
    )

    probabilities = pipeline.predict_proba(X.iloc[test_idx])
    assert len(probabilities) == len(test_idx), (
        "the sampler altered the test set — it must be inactive at predict time"
    )
    assert fitted_stub.n_predict_rows_ == len(test_idx)


def test_zero_recoding_matches_raw_zeros():
    """Every impossible zero in the file becomes exactly one NaN, and no others."""
    frame = make_synthetic(n=400, seed=5)
    path = config.DATA_RAW / "_test_zero_recoding.csv"
    config.ensure_dirs()
    frame.to_csv(path, index=False)
    try:
        X, y = load_pima(path, zeros_to_nan=True, verbose=False)
        for column in config.ZERO_AS_MISSING:
            expected = int((frame[column] == 0).sum())
            assert int(X[column].isna().sum()) == expected, (
                f"{column}: {X[column].isna().sum()} NaN vs {expected} raw zeros"
            )
        # Pregnancies == 0 is real and must survive.
        assert int(X["Pregnancies"].isna().sum()) == 0
        assert set(y.unique()) <= {0, 1}
    finally:
        path.unlink(missing_ok=True)


def test_metrics_match_hand_computation():
    """compute_metrics must agree with the confusion matrix worked out by hand."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05])
    metrics = compute_metrics(y_true, y_prob, threshold=0.5)

    # At 0.5: predicted positive = {0.9, 0.8, 0.7, 0.6} -> 3 TP, 1 FP, 1 FN, 5 TN
    assert (metrics["tp"], metrics["fp"], metrics["fn"], metrics["tn"]) == (3, 1, 1, 5)
    assert math.isclose(metrics["sensitivity"], 3 / 4, rel_tol=1e-9)
    assert math.isclose(metrics["specificity"], 5 / 6, rel_tol=1e-9)
    assert math.isclose(metrics["precision"], 3 / 4, rel_tol=1e-9)
    assert math.isclose(metrics["npv"], 5 / 6, rel_tol=1e-9)
    assert math.isclose(metrics["accuracy"], 8 / 10, rel_tol=1e-9)
    assert math.isclose(metrics["f1"], 0.75, rel_tol=1e-9)


def test_threshold_respects_sensitivity_floor():
    """target_sensitivity must not return a threshold that misses too many cases."""
    rng = np.random.default_rng(0)
    y_true = np.repeat([0, 1], 200)
    y_prob = np.concatenate([rng.beta(2, 5, 200), rng.beta(5, 2, 200)])

    threshold = choose_threshold(
        y_true, y_prob, strategy="target_sensitivity", target_sensitivity=0.9
    )
    achieved = float(((y_prob >= threshold) & (y_true == 1)).sum() / (y_true == 1).sum())
    assert achieved >= 0.9 - 1e-9, f"sensitivity floor missed: {achieved:.3f}"

    youden = choose_threshold(y_true, y_prob, strategy="youden")
    assert 0.0 < youden < 1.0


def test_leaky_protocol_is_optimistic():
    """The point of the whole project: preprocessing before the split inflates scores.

    kNN is used because it is maximally sensitive to the effect — after SMOTE on
    the full dataset, a test point's nearest neighbour is often a synthetic
    point interpolated from that very region.
    """
    from src.leakage import run_leakage_experiment

    X, y = _dataset(n=400, seed=6)
    zoo = model_zoo()
    results = run_leakage_experiment(
        {"knn": zoo["knn"]},
        X,
        y,
        outer_splits=5,
        outer_repeats=1,
        protocols=("correct", "leaky_all"),
        verbose=False,
    )
    means = results.groupby("protocol")["roc_auc"].mean()
    inflation = float(means["leaky_all"] - means["correct"])
    assert inflation > 0.01, (
        f"expected the leaky protocol to look better, got {inflation:+.4f} "
        f"(correct {means['correct']:.3f}, leaky {means['leaky_all']:.3f})"
    )
    print(f"      leaky_all inflated kNN ROC-AUC by {inflation:+.3f}")


# ---------------------------------------------------------------- standalone
def _run_all() -> int:
    tests = [
        value
        for name, value in sorted(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    failures = 0
    print(f"Running {len(tests)} leakage tests\n")
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as error:
            failures += 1
            print(f"  FAIL  {test.__name__}\n        {error}")
        except Exception as error:  # noqa: BLE001
            failures += 1
            print(f"  ERROR {test.__name__}\n        {type(error).__name__}: {error}")

    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run_all())
