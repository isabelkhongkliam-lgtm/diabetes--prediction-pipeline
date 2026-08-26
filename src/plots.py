"""Figures. Every function saves a PNG and returns its path.

Kept separate from ``evaluate.py`` so that the metric code has no plotting
dependency and can run headless in CI.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    precision_recall_curve,
    roc_curve,
)

from . import config

_DPI = 150


def _save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def first_repeat(predictions: pd.DataFrame) -> pd.DataFrame:
    """Use one repeat for pooled curves.

    Pooling all repeats would plot each patient several times and make the
    curves look smoother and tighter than the evidence supports.
    """
    if "repeat" in predictions.columns:
        return predictions[predictions["repeat"] == predictions["repeat"].min()]
    return predictions


# ------------------------------------------------------------------- EDA
def plot_class_balance(y: pd.Series, path: Path | None = None) -> Path:
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "01_class_balance.png"
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    bars = ax.bar(
        ["No diabetes (0)", "Diabetes (1)"],
        counts.values,
        color=["#4C72B0", "#C44E52"],
    )
    for bar, value in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 5,
            f"{value}\n({value / len(y):.1%})",
            ha="center",
            va="bottom",
        )
    ax.set_ylabel("Patients")
    ax.set_title(f"Outcome distribution (n={len(y)})")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_missingness(X: pd.DataFrame, path: Path | None = None) -> Path:
    """Bar chart of missing percentage plus a per-patient missingness map."""
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "02_missingness.png"
    pct = (X.isna().mean() * 100).sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].barh(pct.index[::-1], pct.values[::-1], color="#937860")
    axes[0].set_xlabel("Missing (%)")
    axes[0].set_title("Impossible zeros treated as missing")
    for spine in ("top", "right"):
        axes[0].spines[spine].set_visible(False)
    for index, value in enumerate(pct.values[::-1]):
        if value > 0:
            axes[0].text(value + 0.5, index, f"{value:.1f}%", va="center", fontsize=9)

    axes[1].imshow(
        X.isna().to_numpy(), aspect="auto", cmap="Greys", interpolation="nearest"
    )
    axes[1].set_xticks(range(X.shape[1]))
    axes[1].set_xticklabels(X.columns, rotation=90, fontsize=8)
    axes[1].set_ylabel("Patient (row order)")
    axes[1].set_title("Missingness map (dark = missing)")
    return _save(fig, path)


def plot_feature_distributions(
    X: pd.DataFrame, y: pd.Series, path: Path | None = None
) -> Path:
    """Overlaid histograms per feature, split by outcome."""
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "03_feature_distributions.png"
    columns = list(X.columns)
    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, column in zip(axes, columns):
        observed = X[column]
        bins = np.histogram_bin_edges(observed.dropna(), bins=25)
        ax.hist(
            observed[y == 0].dropna(), bins=bins, alpha=0.6,
            label="No diabetes", color="#4C72B0",
        )
        ax.hist(
            observed[y == 1].dropna(), bins=bins, alpha=0.6,
            label="Diabetes", color="#C44E52",
        )
        ax.set_title(column, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[len(columns):]:
        ax.set_visible(False)
    axes[0].legend(fontsize=8)
    fig.suptitle("Feature distributions by outcome (missing values excluded)", y=1.01)
    fig.tight_layout()
    return _save(fig, path)


def plot_correlation(X: pd.DataFrame, path: Path | None = None) -> Path:
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "04_correlation.png"
    corr = X.corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(
                j, i, f"{corr.iloc[i, j]:.2f}",
                ha="center", va="center", fontsize=7,
                color="white" if abs(corr.iloc[i, j]) > 0.5 else "black",
            )
    fig.colorbar(image, ax=ax, shrink=0.8, label="Pearson r (pairwise complete)")
    ax.set_title("Feature correlations")
    return _save(fig, path)


# --------------------------------------------------------------- evaluation
def plot_roc_pr(predictions: pd.DataFrame, path: Path | None = None) -> Path:
    """Pooled held-out ROC and precision-recall curves, one line per model."""
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "05_roc_pr.png"
    data = first_repeat(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    prevalence = data.groupby("model")["y_true"].mean().mean()
    for model, group in data.groupby("model"):
        fpr, tpr, _ = roc_curve(group["y_true"], group["y_prob"])
        axes[0].plot(fpr, tpr, label=model, linewidth=1.6)
        precision, recall, _ = precision_recall_curve(
            group["y_true"], group["y_prob"]
        )
        axes[1].plot(recall, precision, label=model, linewidth=1.6)

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8, label="chance")
    axes[0].set(xlabel="1 - specificity", ylabel="Sensitivity", title="ROC (held-out folds)")
    axes[1].axhline(prevalence, color="k", linestyle="--", linewidth=0.8, label="chance")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (held-out folds)")
    for ax in axes:
        ax.legend(fontsize=8, loc="lower left" if ax is axes[0] else "upper right")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_calibration(
    predictions: pd.DataFrame, n_bins: int = 10, path: Path | None = None
) -> Path:
    """Reliability curves. A high AUC with a badly calibrated curve means the
    ranking is useful but the predicted probabilities are not."""
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "06_calibration.png"
    data = first_repeat(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for model, group in data.groupby("model"):
        observed, predicted = calibration_curve(
            group["y_true"], group["y_prob"], n_bins=n_bins, strategy="quantile"
        )
        axes[0].plot(predicted, observed, "o-", label=model, linewidth=1.5, markersize=4)
        axes[1].hist(group["y_prob"], bins=25, histtype="step", label=model, linewidth=1.4)

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect")
    axes[0].set(
        xlabel="Mean predicted probability",
        ylabel="Observed fraction positive",
        title=f"Calibration ({n_bins} quantile bins)",
    )
    axes[1].set(
        xlabel="Predicted probability", ylabel="Count",
        title="Predicted risk distribution",
    )
    for ax in axes:
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_model_comparison(
    per_fold: pd.DataFrame,
    metrics: tuple[str, ...] = ("roc_auc", "pr_auc", "sensitivity", "specificity"),
    path: Path | None = None,
) -> Path:
    """Grouped bars, mean over outer folds with fold-to-fold spread as error bars."""
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "07_model_comparison.png"
    metrics = tuple(m for m in metrics if m in per_fold.columns)
    grouped = per_fold.groupby("model")
    means, stds = grouped[list(metrics)].mean(), grouped[list(metrics)].std()
    order = means.sort_values(metrics[0], ascending=False).index
    means, stds = means.loc[order], stds.loc[order]

    x = np.arange(len(order))
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(1.6 * len(order) + 4, 5))
    for offset, metric in enumerate(metrics):
        ax.bar(
            x + offset * width - 0.4 + width / 2,
            means[metric],
            width,
            yerr=stds[metric],
            capsize=3,
            label=metric,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=0.8)
    ax.set_title("Model comparison — nested CV, error bars are fold-to-fold SD")
    ax.legend(fontsize=8, ncol=len(metrics))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_metric_spread(
    per_fold: pd.DataFrame, metric: str = "roc_auc", path: Path | None = None
) -> Path:
    """Box plot of a metric across outer folds.

    This is the figure that shows why a single train/test split is not evidence:
    the boxes are wide.
    """
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / f"08_spread_{metric}.png"
    grouped = per_fold.groupby("model")[metric]
    order = grouped.mean().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(1.4 * len(order) + 3, 5))
    ax.boxplot([grouped.get_group(m).dropna() for m in order], labels=list(order))
    for position, model in enumerate(order, start=1):
        values = grouped.get_group(model).dropna()
        ax.scatter(
            np.random.default_rng(0).normal(position, 0.05, len(values)),
            values, s=12, alpha=0.5, color="#C44E52", zorder=3,
        )
    ax.set_ylabel(metric)
    ax.set_title(f"{metric} across {per_fold.groupby('model').size().max()} outer folds")
    ax.tick_params(axis="x", rotation=20)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)


def plot_confusion(
    y_true, y_pred, title: str = "Confusion matrix", path: Path | None = None
) -> Path:
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / "09_confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        display_labels=["No diabetes", "Diabetes"],
        cmap="Blues", colorbar=False, ax=ax,
    )
    ax.set_title(title)
    fig.tight_layout()
    return _save(fig, path)


def plot_leakage_comparison(
    leakage: pd.DataFrame, metric: str = "roc_auc", path: Path | None = None
) -> Path:
    """Side-by-side bars for the naive and fold-confined protocols."""
    import matplotlib.pyplot as plt

    path = path or config.FIGURES / f"10_leakage_{metric}.png"
    pivot_mean = leakage.pivot_table(index="model", columns="protocol", values=metric, aggfunc="mean")
    pivot_std = leakage.pivot_table(index="model", columns="protocol", values=metric, aggfunc="std")
    protocols = [p for p in ("leaky", "correct") if p in pivot_mean.columns]
    pivot_mean = pivot_mean.sort_values(protocols[-1], ascending=False)
    pivot_std = pivot_std.loc[pivot_mean.index]

    x = np.arange(len(pivot_mean))
    width = 0.38
    colours = {"leaky": "#C44E52", "correct": "#4C72B0"}
    fig, ax = plt.subplots(figsize=(1.7 * len(pivot_mean) + 4, 5))
    for offset, protocol in enumerate(protocols):
        ax.bar(
            x + (offset - 0.5) * width,
            pivot_mean[protocol],
            width,
            yerr=pivot_std[protocol],
            capsize=3,
            label={"leaky": "preprocess before split (naive)",
                   "correct": "preprocess inside folds"}[protocol],
            color=colours[protocol],
        )
    if len(protocols) == 2:
        for position, model in enumerate(pivot_mean.index):
            gap = pivot_mean.loc[model, "leaky"] - pivot_mean.loc[model, "correct"]
            ax.text(
                position,
                max(pivot_mean.loc[model, protocols]) + 0.04,
                f"{gap:+.3f}",
                ha="center", fontsize=9, fontweight="bold",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(pivot_mean.index, rotation=20, ha="right")
    ax.set_ylabel(metric)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Optimism from preprocessing before the split ({metric})")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, path)
