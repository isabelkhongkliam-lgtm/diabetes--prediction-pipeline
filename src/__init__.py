"""Diabetes prediction from the Pima Indians Diabetes Database.

Modules
-------
config      Paths and project-wide constants.
data        Loading, schema validation, impossible-zero handling.
pipelines   Leakage-free model pipelines (impute -> scale -> resample -> classifier).
evaluate    Nested cross-validation, clinical metrics, figures.
leakage     The headline experiment: naive vs. fold-confined preprocessing.
explain     SHAP importances and logistic-regression odds ratios.
train       Command-line entry point.
"""
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

__version__ = "0.1.0"
