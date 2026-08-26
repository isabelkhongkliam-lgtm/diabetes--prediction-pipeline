"""Generate notebooks/01_exploration.ipynb.

Building the notebook from a script keeps the JSON valid and makes the notebook
regenerable. Run it from the project root:

    python tools/build_notebook.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "notebooks" / "01_exploration.ipynb"


def markdown(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().split("\n")}


def code(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines[:-1]] + [lines[-1]],
    }


CELLS = [
    markdown(
        """
# Diabetes prediction — exploration

Pima Indians Diabetes Database: 768 women of Pima heritage, aged 21 and over,
eight predictors and a binary diabetes outcome.

Two things to establish before any modelling, because they determine what the
rest of the project is allowed to claim:

1. How much of this data is actually measured, rather than recorded as zero and
   silently treated as a real value.
2. Whether the missingness is related to the outcome, because if it is, an
   imputed value carries label information.

Nothing in this notebook fits a model on the full dataset and then reports a
score on it. Model results live in `src/train.py`, where preprocessing is
confined to training folds.
"""
    ),
    code(
        """
%load_ext autoreload
%autoreload 2

import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config, data, plots

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 30)
plt.rcParams["figure.dpi"] = 110
"""
    ),
    markdown("## 1. Load"),
    code(
        """
X, y = data.load_pima()
X.head()
"""
    ),
    markdown(
        """
## 2. Data quality

`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin` and `BMI` cannot be zero
in a living patient, so a zero means "not measured". `Pregnancies` is excluded
from that list — zero there is a real value.

Look at the missing percentages before deciding anything else. If insulin is
missing for roughly half the cohort, then a model that leans on insulin is
leaning mostly on imputed numbers.
"""
    ),
    code(
        """
quality = data.quality_report(X, y)
quality
"""
    ),
    code(
        """
print(f"Rows with no missing values: {X.notna().all(axis=1).sum()} of {len(X)}")
print(f"Duplicated feature rows:     {X.duplicated().sum()}")
print(f"Outcome prevalence:          {y.mean():.1%}")
print()
print("A model predicting 'no diabetes' for everyone would score "
      f"{1 - y.mean():.1%} accuracy. That is the number to beat, not 50%.")
"""
    ),
    markdown(
        """
## 3. Is the missingness informative?

If a measurement is absent at different rates in the two outcome groups, the
data are not missing at random. That matters twice over: imputation becomes
biased, and the *fact* of missingness becomes a usable predictor — which may be
an artefact of how the study was run rather than anything physiological.
"""
    ),
    code(
        """
data.missingness_vs_outcome(X, y)
"""
    ),
    markdown("## 4. Figures"),
    code(
        """
plots.plot_class_balance(y)
plots.plot_missingness(X)
plots.plot_feature_distributions(X, y)
plots.plot_correlation(X)

from IPython.display import Image, display

for name in ["01_class_balance", "02_missingness", "03_feature_distributions", "04_correlation"]:
    display(Image(str(config.FIGURES / f"{name}.png")))
"""
    ),
    markdown(
        """
## 5. Univariate separation

Which single features separate the classes at all? Compare medians in the
observed data only — filling in missing values first would blur exactly the
comparison being made.
"""
    ),
    code(
        """
comparison = pd.DataFrame({
    "median_negative": X[y == 0].median(),
    "median_positive": X[y == 1].median(),
    "n_observed": X.notna().sum(),
})
comparison["difference"] = comparison["median_positive"] - comparison["median_negative"]
comparison["standardised_difference"] = (
    (X[y == 1].mean() - X[y == 0].mean()) / X.std()
)
comparison.sort_values("standardised_difference", key=abs, ascending=False).round(3)
"""
    ),
    markdown(
        """
## 6. The leakage demonstration, in miniature

The full experiment is in `src/leakage.py`. This is the same idea at small
scale, and it is the single most useful cell in the notebook: identical model,
identical data, the only difference being *where* preprocessing happens.
"""
    ),
    code(
        """
from src.leakage import run_leakage_experiment, leakage_summary, headline_sentence
from src.pipelines import model_zoo

zoo = model_zoo()
subset = {name: zoo[name] for name in ["knn", "logistic"] if name in zoo}

results = run_leakage_experiment(subset, X, y, outer_repeats=2)
print()
print(headline_sentence(results))
"""
    ),
    code(
        """
leakage_summary(results)[
    ["model", "protocol", "roc_auc_correct", "roc_auc_leaky", "roc_auc_inflation",
     "accuracy_correct", "accuracy_leaky", "accuracy_inflation"]
]
"""
    ),
    markdown(
        """
## 7. Where to go from here

Run the full analysis from a terminal rather than the notebook, so the results
are reproducible and land in `reports/`:

```
python -m src.train --stage all
```

Then write the report from `reports/RESULTS.md` and the figures in
`reports/figures/`. Keep the notebook for exploration; do not quote numbers from
it, because cells run out of order are not reproducible evidence.
"""
    ),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


def main() -> None:
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(NOTEBOOK, indent=1), encoding="utf-8")
    print(f"Wrote {DESTINATION} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
