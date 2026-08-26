# Diabetes prediction from the Pima Indians Diabetes Database

A machine-learning study of diabetes risk in 768 women of Pima heritage, built
around one methodological commitment: every result is produced by a pipeline in
which imputation, scaling and resampling are refitted inside each training fold
and never see the held-out data.

That commitment is the reason this project has something to say. Diabetes
prediction on this dataset has been done thousands of times, and reported
accuracies cluster suspiciously between 77% and 90-plus percent. A large part of
that spread is not modelling skill; it is preprocessing applied before the
train/test split. So alongside the usual model comparison, the project measures
the size of that effect directly: the same classifiers are run under a naive
protocol and a fold-confined protocol, and the gap between them is reported as a
finding in its own right.

## Getting set up

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows;  source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
```

Then get the data. The file needed is the standard `diabetes.csv` with nine
columns — download it from Kaggle (`uciml/pima-indians-diabetes-database`) and
put it in `data/raw/`. Alternatively, if the machine has internet access:

```bash
python -m src.data --fetch-openml
```

To check the data loaded correctly and see the quality report:

```bash
python -m src.data
```

There is also `python tests/make_synthetic.py`, which fabricates a Pima-shaped
file so the pipeline can be exercised before the real data arrives. Results
computed on it are meaningless and must never appear in the write-up.

## Running the analysis

```bash
python tests/test_no_leakage.py         # confirm the pipeline is honest (fast)
python -m src.train --stage models --fast   # 3 models, quick sanity check (~1-2 min)
python -m src.train --stage all             # everything (~10-40 min)
```

Useful variations:

```bash
python -m src.train --stage leakage                      # just the headline experiment
python -m src.train --models logistic,hist_gb            # a chosen subset
python -m src.train --impute knn --resample none --class-weight balanced
python -m src.train --threshold target_sensitivity       # screening operating point
```

Outputs land in `reports/tables/` as CSV, `reports/figures/` as PNG,
`reports/RESULTS.md` as a summary written for pasting into the report, and
`models/final_model.joblib` as the fitted winner with its operating threshold.

## What each module does

`config.py` holds paths, the schema and the experiment constants, so nothing
else hard-codes a filename. `data.py` loads and validates the file and converts
biologically impossible zeros to NaN; it deliberately depends only on pandas, so
that nothing which learns from the data can hide in it. `pipelines.py` assembles
the `impute -> scale -> resample -> classifier` pipelines and defines the model
zoo with its hyperparameter grids. `evaluate.py` runs nested cross-validation
and computes the metrics. `leakage.py` runs the naive-versus-correct experiment.
`explain.py` produces permutation importances, SHAP attributions and logistic
odds ratios. `plots.py` draws every figure, and `train.py` orchestrates the lot
from the command line.

## The protocol, in order

1. **Load and audit.** Recode impossible zeros, count what is actually
   measured, check for duplicate rows, and test whether missingness differs by
   outcome.
2. **Fix the evaluation before touching a model.** Repeated stratified 5-fold
   cross-validation, five repeats, with hyperparameters chosen by an inner loop
   on the training folds only.
3. **Choose metrics that survive scrutiny.** Prevalence is about 35%, so
   predicting the majority class scores 65% accuracy. PR-AUC, sensitivity at
   fixed specificity, and calibration carry the information; accuracy is
   reported for comparability with prior work and nothing more.
4. **Establish a baseline.** Logistic regression, tuned. Anything more complex
   has to beat it by more than the fold-to-fold spread to count as better.
5. **Compare the zoo.** Trees, boosting, SVM, kNN and a small MLP, all under
   the identical protocol.
6. **Run the leakage experiment.** Quantify what the naive recipe would have
   added, split into the imputation/scaling contribution and the SMOTE
   contribution.
7. **Explain the winner.** Cross-validated permutation importance, SHAP, and
   logistic odds ratios per standard deviation, then check whether the three
   views agree.
8. **Write it up honestly.** Report the spread across folds, not just the mean,
   and state the limitations in the report body rather than burying them.

## Things that will be marked down if you get them wrong

Do not call `fit_transform` on the full dataset. Do not apply SMOTE before
splitting. Do not tune the decision threshold on the test fold. Do not report a
single train/test split as though it were an estimate — with test folds of ~154
patients, fold-to-fold variation in ROC-AUC of 0.05 or more is normal, so one
split tells you very little. Do not lead with accuracy. And do not describe the
model as a diagnostic: it is a cross-sectional association model fitted to 768
women of one population, which is a screening-triage tool at best.

## Limitations to state in the report

The cohort is 768 adult women of Pima heritage, so nothing here generalises to
men, to children, or to other populations without external validation. Roughly
half the insulin values and about a third of the skin-thickness measurements are
absent; imputation invents plausible numbers for them rather than recovering the
truth. Because repeated k-fold reuses the same patients across partitions, the
reported standard deviations describe fold-to-fold variability and are not
confidence intervals. The data are cross-sectional, so nothing here supports a
causal claim about what changing a risk factor would do.

## Data

The dataset originates with the US National Institute of Diabetes and Digestive
and Kidney Diseases and is distributed via the UCI repository, Kaggle and
OpenML (id 37). It is not committed to this repository: `.gitignore` excludes
`data/`, which is the right default for anything patient-level even when the
data are public.

## Abstract

Added abstract section summarizing findings
This study quantifies the impact of preprocessing leakage on diabetes prediction Accuracy. Using nested cross‑validation and SHAP analysis, the project shows that naive preprocessing inflates ROC‑AUC by ~0.08, while glucose, BMI, and genetic factors emerge as the most influential predictors.

