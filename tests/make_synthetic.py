"""Generate a SYNTHETIC, Pima-shaped dataset for smoke-testing the pipeline.

This exists so the whole pipeline can be exercised before the real CSV is in
place, and so the leakage tests have data to run on in CI.

    python tests/make_synthetic.py

WARNING: these numbers are drawn from hand-tuned distributions. They are not
real patients and carry no clinical meaning. Never report a result computed on
this file. Real results require data/raw/diabetes.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

# Approximate missingness rates of the real dataset, for realism.
MISSING_RATES = {
    "Glucose": 0.007,
    "BloodPressure": 0.046,
    "SkinThickness": 0.296,
    "Insulin": 0.487,
    "BMI": 0.014,
}

TARGET_PREVALENCE = 0.349


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _solve_intercept(signal: np.ndarray, target: float) -> float:
    """Bisect for the intercept that makes mean predicted risk equal ``target``."""
    low, high = -50.0, 50.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if _sigmoid(signal + mid).mean() < target:
            low = mid
        else:
            high = mid
    return (low + high) / 2.0


def make_synthetic(
    n: int = config.EXPECTED_N_ROWS,
    seed: int = 0,
    missing_depends_on_outcome: bool = False,
) -> pd.DataFrame:
    """Return a synthetic dataset with the Pima schema."""
    rng = np.random.default_rng(seed)

    age = np.clip(21 + rng.gamma(2.0, 6.0, n), 21, 81)
    pregnancies = np.clip(rng.poisson(0.06 * age, n), 0, 17)
    bmi = np.clip(rng.normal(32.0, 7.0, n), 18.2, 67.1)
    glucose = np.clip(
        rng.normal(110 + 0.35 * (bmi - 32) + 0.25 * (age - 33), 25.0, n), 44, 199
    )
    blood_pressure = np.clip(
        rng.normal(69 + 0.25 * (bmi - 32) + 0.15 * (age - 33), 12.0, n), 30, 122
    )
    skin_thickness = np.clip(rng.normal(20 + 0.55 * (bmi - 32), 10.0, n), 7, 99)
    insulin = np.clip(
        np.exp(rng.normal(4.4 + 0.012 * (glucose - 110), 0.55, n)), 14, 846
    )
    pedigree = np.clip(np.exp(rng.normal(np.log(0.37), 0.55, n)), 0.078, 2.42)

    signal = (
        0.032 * glucose
        + 0.075 * (bmi - 32)
        + 0.028 * (age - 33)
        + 0.90 * pedigree
        + 0.12 * pregnancies
    )
    risk = _sigmoid(signal + _solve_intercept(signal, TARGET_PREVALENCE))
    outcome = rng.binomial(1, risk)

    frame = pd.DataFrame(
        {
            "Pregnancies": pregnancies.astype(int),
            "Glucose": np.round(glucose).astype(int),
            "BloodPressure": np.round(blood_pressure).astype(int),
            "SkinThickness": np.round(skin_thickness).astype(int),
            "Insulin": np.round(insulin).astype(int),
            "BMI": np.round(bmi, 1),
            "DiabetesPedigreeFunction": np.round(pedigree, 3),
            "Age": np.round(age).astype(int),
            "Outcome": outcome.astype(int),
        }
    )

    # Encode "not measured" the way the real file does: as a literal 0.
    for column, rate in MISSING_RATES.items():
        if missing_depends_on_outcome:
            # Mildly outcome-dependent, to exercise the MNAR diagnostic.
            per_row = np.where(frame["Outcome"] == 1, rate * 0.7, rate * 1.2)
        else:
            per_row = np.full(len(frame), rate)
        frame.loc[rng.random(len(frame)) < per_row, column] = 0

    return frame[config.PIMA_COLUMNS]


def main() -> None:
    config.ensure_dirs()
    destination = config.DATA_RAW / "synthetic_pima.csv"
    frame = make_synthetic()
    frame.to_csv(destination, index=False)

    print("=" * 68)
    print("SYNTHETIC DATA — for smoke tests only, never for reported results.")
    print("=" * 68)
    print(f"Wrote {len(frame)} rows to {destination}")
    print(f"Prevalence: {frame['Outcome'].mean():.1%}")
    zeros = {c: int((frame[c] == 0).sum()) for c in config.ZERO_AS_MISSING}
    print(f"Zeros injected: {zeros}")


if __name__ == "__main__":
    main()
