"""Loading and schema validation for the Pima Indians Diabetes Database.

Design note: this module depends only on pandas and numpy, never on
scikit-learn. All imputation and scaling lives inside the cross-validation
pipelines in ``pipelines.py``, because a fitted imputer is a *model parameter* —
estimating it on the full dataset leaks test-fold information into training and
is the single most common flaw in published Pima notebooks.

What this module does do is replace biologically impossible zeros with NaN.
That is not leakage: it encodes a fact about how the dataset was recorded
(0 mg/dL glucose means "not measured", not "no glucose") and uses no
cross-row statistics whatsoever.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

# Column names used by the OpenML / Weka distribution of the same dataset.
_ALIASES = {
    "preg": "Pregnancies",
    "plas": "Glucose",
    "pres": "BloodPressure",
    "skin": "SkinThickness",
    "insu": "Insulin",
    "mass": "BMI",
    "pedi": "DiabetesPedigreeFunction",
    "age": "Age",
    "class": "Outcome",
    "target": "Outcome",
    "diabetes": "Outcome",
    "outcome": "Outcome",
    "pregnancies": "Pregnancies",
    "glucose": "Glucose",
    "bloodpressure": "BloodPressure",
    "blood_pressure": "BloodPressure",
    "skinthickness": "SkinThickness",
    "skin_thickness": "SkinThickness",
    "insulin": "Insulin",
    "bmi": "BMI",
    "diabetespedigreefunction": "DiabetesPedigreeFunction",
    "diabetes_pedigree_function": "DiabetesPedigreeFunction",
}


class DataFormatError(ValueError):
    """Raised when a file cannot be interpreted as the Pima dataset."""


# --------------------------------------------------------------- discovery
def find_data_file(explicit: str | Path | None = None) -> Path:
    """Return the path to the dataset, searching ``data/raw`` if not given."""
    if explicit is not None:
        path = Path(explicit)
        if not path.is_absolute():
            # Allow both "data/raw/diabetes.csv" and a bare filename.
            for base in (Path.cwd(), config.ROOT, config.DATA_RAW):
                if (base / path).exists():
                    return (base / path).resolve()
        if path.exists():
            return path.resolve()
        raise FileNotFoundError(f"No such data file: {explicit}")

    for name in config.CANDIDATE_DATA_FILES:
        candidate = config.DATA_RAW / name
        if candidate.exists():
            return candidate.resolve()

    # Last resort: any single CSV sitting in data/raw.
    csvs = sorted(config.DATA_RAW.glob("*.csv"))
    if len(csvs) == 1:
        return csvs[0].resolve()

    raise FileNotFoundError(
        "Could not find the dataset.\n"
        f"Looked in: {config.DATA_RAW}\n"
        f"Expected one of: {', '.join(config.CANDIDATE_DATA_FILES[:3])}\n\n"
        "Fix it either way:\n"
        "  1. Download 'diabetes.csv' (Kaggle: uciml/pima-indians-diabetes-database)\n"
        "     and drop it in data/raw/ ; or\n"
        "  2. Run: python -m src.data --fetch-openml   (needs internet); or\n"
        "  3. Run: python tests/make_synthetic.py      (fake data, smoke tests only)"
    )


# --------------------------------------------------------------- parsing
def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map known column-name variants onto the canonical schema."""
    renamed = {}
    for col in df.columns:
        key = str(col).strip().lower().replace(" ", "_")
        if key in _ALIASES:
            renamed[col] = _ALIASES[key]
        elif str(col).strip() in config.PIMA_COLUMNS:
            renamed[col] = str(col).strip()
    return df.rename(columns=renamed)


def _read_any(path: Path) -> pd.DataFrame:
    """Read the file whether or not it carries a header row."""
    sep = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","

    df = pd.read_csv(path, sep=sep)
    df = _normalise_columns(df)
    if set(config.PIMA_COLUMNS).issubset(df.columns):
        return df

    # The raw UCI file is headerless: the first record was consumed as a header.
    if df.shape[1] == len(config.PIMA_COLUMNS):
        headerless = pd.read_csv(path, sep=sep, header=None)
        if headerless.shape[1] == len(config.PIMA_COLUMNS):
            first_row_numeric = all(
                pd.to_numeric(pd.Series([v]), errors="coerce").notna().iloc[0]
                for v in headerless.iloc[0]
            )
            if first_row_numeric:
                headerless.columns = config.PIMA_COLUMNS
                return headerless

    raise DataFormatError(
        f"{path.name} does not look like the Pima dataset.\n"
        f"Found columns: {list(df.columns)}\n"
        f"Expected: {config.PIMA_COLUMNS}"
    )


def _coerce_target(series: pd.Series) -> pd.Series:
    """Map the outcome column to integer 0/1 whatever form it arrives in."""
    if series.dtype == object or isinstance(series.dtype, pd.CategoricalDtype):
        text = series.astype(str).str.strip().str.lower()
        mapping = {
            "tested_positive": 1, "tested_negative": 0,
            "positive": 1, "negative": 0,
            "yes": 1, "no": 0,
            "true": 1, "false": 0,
            "1": 1, "0": 0,
        }
        unknown = sorted(set(text) - set(mapping))
        if unknown:
            raise DataFormatError(f"Unrecognised outcome labels: {unknown}")
        return text.map(mapping).astype(int)

    numeric = pd.to_numeric(series, errors="coerce")
    values = set(numeric.dropna().unique())
    if not values.issubset({0, 1}):
        raise DataFormatError(
            f"Outcome must be binary 0/1, found values: {sorted(values)[:10]}"
        )
    if numeric.isna().any():
        raise DataFormatError("Outcome column contains missing values.")
    return numeric.astype(int)


# --------------------------------------------------------------- public API
def load_pima(
    path: str | Path | None = None,
    zeros_to_nan: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the dataset and return ``(X, y)``.

    Parameters
    ----------
    path
        Explicit file path. If ``None``, ``data/raw`` is searched.
    zeros_to_nan
        Replace impossible zeros in the five affected columns with NaN.
        Leave ``True`` unless you are deliberately reproducing the naive
        preprocessing used by most published Pima notebooks.
    verbose
        Print a short load summary.

    Returns
    -------
    X : DataFrame of the eight features, float dtype, NaN for missing.
    y : Series of 0/1 integers named ``Outcome``.
    """
    resolved = find_data_file(path)
    df = _read_any(resolved)
    df = df[config.PIMA_COLUMNS].copy()

    y = _coerce_target(df[config.TARGET])
    X = df[config.FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)

    if X.isna().any().any() and not zeros_to_nan:
        warnings.warn(
            "The source file already contains missing values; "
            "zeros_to_nan=False will not remove them.",
            stacklevel=2,
        )

    if zeros_to_nan:
        for col in config.ZERO_AS_MISSING:
            X.loc[X[col] == 0, col] = np.nan

    if len(X) != config.EXPECTED_N_ROWS:
        warnings.warn(
            f"Expected {config.EXPECTED_N_ROWS} rows for the canonical Pima "
            f"dataset, found {len(X)}. Check you have the right file "
            f"({resolved.name}).",
            stacklevel=2,
        )

    if "synthetic" in resolved.name.lower():
        banner = "!" * 70
        print(banner)
        print("WARNING: this is SYNTHETIC data, generated by tests/make_synthetic.py.")
        print("It is for smoke-testing the pipeline only. Any number produced from")
        print("it is meaningless. Put the real diabetes.csv in data/raw/ before")
        print("reporting anything.")
        print(banner)
        warnings.warn(
            f"Loaded synthetic data ({resolved.name}) — results are not real.",
            stacklevel=2,
        )

    if verbose:
        prevalence = y.mean()
        print(f"Loaded {resolved.name}: {X.shape[0]} rows x {X.shape[1]} features")
        print(
            f"  Outcome: {int(y.sum())} positive / {int((1 - y).sum())} negative "
            f"(prevalence {prevalence:.1%}, imbalance ratio "
            f"{(1 - prevalence) / max(prevalence, 1e-9):.2f}:1)"
        )
        if zeros_to_nan:
            total_missing = int(X.isna().sum().sum())
            complete = int(X.notna().all(axis=1).sum())
            print(
                f"  Impossible zeros -> NaN: {total_missing} cells; "
                f"{complete}/{len(X)} rows fully complete "
                f"({complete / len(X):.1%})"
            )

    return X, y


def missingness_report(X: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing counts and percentages, worst first."""
    missing = X.isna().sum()
    report = pd.DataFrame(
        {
            "missing": missing.astype(int),
            "missing_pct": (missing / len(X) * 100).round(2),
            "n_observed": X.notna().sum().astype(int),
        }
    )
    return report.sort_values("missing", ascending=False)


def quality_report(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Data-quality summary: missingness, range violations, duplicates flagged separately."""
    rows = []
    for col in X.columns:
        series = X[col]
        low, high = config.PLAUSIBLE_RANGES[col]
        observed = series.dropna()
        out_of_range = int(((observed < low) | (observed > high)).sum())
        rows.append(
            {
                "feature": col,
                "missing": int(series.isna().sum()),
                "missing_pct": round(series.isna().mean() * 100, 2),
                "min": round(float(observed.min()), 3) if len(observed) else np.nan,
                "median": round(float(observed.median()), 3) if len(observed) else np.nan,
                "max": round(float(observed.max()), 3) if len(observed) else np.nan,
                "plausible_low": low,
                "plausible_high": high,
                "out_of_range": out_of_range,
            }
        )
    report = pd.DataFrame(rows).set_index("feature")

    n_dup = int(X.duplicated().sum())
    if n_dup:
        warnings.warn(
            f"{n_dup} duplicated feature rows. Duplicates spanning a train/test "
            "split inflate scores; check before reporting results.",
            stacklevel=2,
        )
    return report


def missingness_vs_outcome(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Is missingness itself predictive?

    If a measurement is missing more often in one outcome group, the data are
    not missing-at-random and an imputed value silently carries label
    information. Worth a paragraph in the report either way.
    """
    rows = []
    for col in config.ZERO_AS_MISSING:
        is_missing = X[col].isna()
        if not is_missing.any():
            continue
        rate_pos = float(is_missing[y == 1].mean())
        rate_neg = float(is_missing[y == 0].mean())
        rows.append(
            {
                "feature": col,
                "missing_rate_positive": round(rate_pos * 100, 2),
                "missing_rate_negative": round(rate_neg * 100, 2),
                "difference_pp": round((rate_pos - rate_neg) * 100, 2),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=[
                "feature",
                "missing_rate_positive",
                "missing_rate_negative",
                "difference_pp",
            ]
        )
    return (
        pd.DataFrame(rows)
        .set_index("feature")
        .sort_values("difference_pp", key=abs, ascending=False)
    )


def fetch_openml_copy(destination: Path | None = None) -> Path:
    """Download the dataset from OpenML and save it in canonical CSV form.

    Requires internet and scikit-learn. Only a convenience: downloading
    'diabetes.csv' by hand into data/raw is equally good.
    """
    from sklearn.datasets import fetch_openml  # imported lazily, optional dep

    config.ensure_dirs()
    destination = Path(destination) if destination else config.DATA_RAW / "diabetes.csv"

    bunch = fetch_openml(data_id=37, as_frame=True)
    frame = _normalise_columns(bunch.frame)
    missing = set(config.PIMA_COLUMNS) - set(frame.columns)
    if missing:
        raise DataFormatError(f"OpenML copy is missing columns: {sorted(missing)}")

    frame = frame[config.PIMA_COLUMNS].copy()
    frame[config.TARGET] = _coerce_target(frame[config.TARGET])
    frame.to_csv(destination, index=False)
    print(f"Saved {len(frame)} rows to {destination}")
    return destination


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Inspect or fetch the dataset.")
    parser.add_argument("--data", default=None, help="Path to the CSV.")
    parser.add_argument(
        "--fetch-openml",
        action="store_true",
        help="Download the dataset from OpenML into data/raw/diabetes.csv.",
    )
    args = parser.parse_args()

    if args.fetch_openml:
        fetch_openml_copy()

    X, y = load_pima(args.data)
    print("\nData quality")
    print(quality_report(X, y).to_string())
    print("\nIs missingness related to the outcome?")
    report = missingness_vs_outcome(X, y)
    print(report.to_string() if len(report) else "  (no missing values)")


if __name__ == "__main__":
    _main()
