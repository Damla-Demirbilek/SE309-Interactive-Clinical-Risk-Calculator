"""Per-patient explanation of the risk model: which variables raise or lower the risk.

Method (logistic regression, docs/interfaces.md section 6):

    log-odds = intercept + sum over model inputs of  coefficient x input value

The model sees standardised numeric values (mean 0, sd 1 on the training data)
and one-hot columns for the categorical variables. So for one patient:

- numeric variable:      contribution = coefficient x standardised value
                         (0 for a patient at the training average)
- categorical variable:  contribution = sum of coefficient x one-hot value over
                         that variable's columns, i.e. the coefficient of the
                         patient's own category

Contributions are in log-odds. Positive = raises the risk, negative = lowers it.
They add up exactly: intercept + sum(contributions) = the model's log-odds,
which is what tests/test_explain.py checks.

A missing value is imputed inside the pipeline first, so it gets the
contribution of the imputed value (training median / most frequent category).

Usage:
    from src.explain import explain, top_contributions
    contributions = explain(model, patient)       # {feature: contribution}, largest |value| first
    top_contributions(contributions, n=5)         # what the app shows
"""

import numpy as np
import pandas as pd

from src.schema import FEATURE_NAMES

TOP_N = 5


# ------------------------------------------------------------ model parts


def _unwrap(model):
    """Return (preprocessor, logistic_regression) from the fitted risk model.

    Expects the Pipeline from src/train.py: steps "preprocess" and "model".
    If the classifier is calibrated (CalibratedClassifierCV, from 15 Dec),
    the explanation uses the underlying logistic regression, i.e. the
    log-odds before calibration.
    """
    try:
        preprocess = model.named_steps["preprocess"]
        classifier = model.named_steps["model"]
    except (AttributeError, KeyError) as error:
        raise TypeError(
            "explain() needs the Pipeline from src/train.py with steps 'preprocess' and 'model'."
        ) from error

    if hasattr(classifier, "calibrated_classifiers_"):
        classifier = classifier.calibrated_classifiers_[0].estimator
    if not hasattr(classifier, "coef_"):
        raise TypeError("explain() works for linear models with coef_ (logistic regression).")
    return preprocess, classifier


def _columns_per_feature(preprocess):
    """Map every original feature to the indices of its columns in the model input.

    Uses the fitted ColumnTransformer: a numeric feature has one column; a
    categorical feature has one column per category seen in training.
    """
    columns = {}
    for name, transformer, features in preprocess.transformers_:
        if name == "remainder" or transformer == "drop":
            continue
        block = preprocess.output_indices_[name]
        start = block.start
        encoder = _last_step(transformer)
        if hasattr(encoder, "categories_"):
            widths = [len(categories) for categories in encoder.categories_]
        else:
            widths = [1] * len(features)
        for feature, width in zip(features, widths):
            columns[feature] = list(range(start, start + width))
            start += width
    return columns


def _last_step(transformer):
    return transformer.steps[-1][1] if hasattr(transformer, "steps") else transformer


def _as_frame(patient):
    """Accept a one-row DataFrame (interface) or a dict of form values."""
    if isinstance(patient, dict):
        patient = pd.DataFrame([patient])
    if not isinstance(patient, pd.DataFrame):
        raise TypeError("patient must be a one-row DataFrame or a dict.")
    if len(patient) != 1:
        raise ValueError(f"explain() takes one patient, got {len(patient)} rows.")
    missing = [name for name in FEATURE_NAMES if name not in patient.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    return patient[FEATURE_NAMES]


# ------------------------------------------------------------ explanation


def log_odds_parts(model, patient):
    """Return (intercept, {feature: contribution}) in log-odds, unsorted.

    intercept + sum of the contributions = the model's log-odds for this patient.
    """
    preprocess, classifier = _unwrap(model)
    x = preprocess.transform(_as_frame(patient))
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float).ravel()
    weights = classifier.coef_.ravel() * x

    contributions = {
        feature: float(weights[indices].sum())
        for feature, indices in _columns_per_feature(preprocess).items()
    }
    return float(classifier.intercept_[0]), contributions


def explain(model, patient):
    """Contribution of every variable to this patient's risk, largest first.

    model:   fitted risk model (models/risk_model.joblib)
    patient: one-row DataFrame with the columns in FEATURE_NAMES (raw units, NaN allowed),
             or a dict of the same values
    Returns: {feature_name: contribution in log-odds}, sorted by absolute size.
             Positive raises the risk, negative lowers it.
    """
    _, contributions = log_odds_parts(model, patient)
    return dict(sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True))


def top_contributions(contributions, n=TOP_N):
    """The n largest contributions (by absolute size), as the app shows them."""
    ordered = sorted(contributions.items(), key=lambda item: abs(item[1]), reverse=True)
    return dict(ordered[:n])
