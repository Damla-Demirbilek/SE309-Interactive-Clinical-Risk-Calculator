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

Global importance (notebook section 7, report 4.3) compares two views of the
whole model on the held-out test set:

- mean |contribution|: the per-patient method above, averaged over patients
- permutation importance: how much the ROC-AUC drops when one variable's
  values are shuffled (model-agnostic, works for any model)

If both methods rank the variables in a similar order, the per-patient
explanations in the app rest on the same variables that drive the model's
performance.

Usage:
    from src.explain import explain, top_contributions
    contributions = explain(model, patient)       # {feature: contribution}, largest |value| first
    top_contributions(contributions, n=5)         # what the app shows

    python -m src.explain          # global importance table on the test set
    python -m src.explain --save   # also images/importance_comparison.png
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.schema import FEATURE_NAMES, FEATURES

TOP_N = 5
SEED = 42
N_REPEATS = 30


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


def plot_contributions(contributions, n=TOP_N, title=None, values=None):
    """Horizontal bars for one patient: red raises the risk, blue lowers it.

    contributions: output of explain(); the n largest are drawn, largest at the top.
    values: optional dict of the patient's form values, shown next to each label.
    """
    import matplotlib.pyplot as plt

    from src.plot_style import COLORS, apply_style

    apply_style()
    top = list(top_contributions(contributions, n).items())[::-1]
    labels = []
    for name, _ in top:
        label = FEATURES[name]["label"]
        if values is not None and name in values:
            value = values[name]
            options = FEATURES[name].get("options")
            shown = options.get(value, value) if options else f"{value:g} {FEATURES[name].get('unit') or ''}".strip()
            label = f"{label}: {shown}"
        labels.append(label)
    sizes = [value for _, value in top]
    colours = [COLORS["raises_risk"] if v > 0 else COLORS["lowers_risk"] for v in sizes]

    fig, ax = plt.subplots(figsize=(6.8, 0.5 * len(top) + 1.6))
    ax.barh(labels, sizes, color=colours)
    ax.axvline(0, color=COLORS["reference"], linewidth=0.8)
    ax.set_xlabel("Contribution (log-odds): + raises the risk, − lowers it")
    ax.set_title(title or f"Top {len(top)} variables for this patient")
    fig.tight_layout()
    return fig


# ------------------------------------------------------- global importance


def mean_abs_contributions(model, X):
    """Average size of each variable's contribution over the patients in X (log-odds).

    The global version of explain(): it says how much each variable moves the
    risk of a typical patient, whatever the direction.
    """
    X = _as_frame_many(X)
    preprocess, classifier = _unwrap(model)
    x = preprocess.transform(X)
    x = np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)
    weights = x * classifier.coef_.ravel()
    columns = _columns_per_feature(preprocess)
    values = {feature: float(np.abs(weights[:, idx].sum(axis=1)).mean()) for feature, idx in columns.items()}
    return pd.Series(values, name="mean_abs_contribution").sort_values(ascending=False)


def permutation_table(model, X, y, n_repeats=N_REPEATS, scoring="roc_auc", seed=SEED):
    """Drop in `scoring` when one variable is shuffled, mean and sd over n_repeats.

    Shuffles the raw columns (one original variable at a time), so one-hot
    columns of the same variable move together.
    """
    X = _as_frame_many(X)
    result = permutation_importance(
        model, X, np.asarray(y), scoring=scoring, n_repeats=n_repeats, random_state=seed
    )
    table = pd.DataFrame(
        {"permutation_mean": result.importances_mean, "permutation_sd": result.importances_std},
        index=FEATURE_NAMES,
    )
    return table.sort_values("permutation_mean", ascending=False)


def compare_importance(model, X, y, n_repeats=N_REPEATS, scoring="roc_auc", seed=SEED):
    """Both global importances side by side, with their ranks (1 = most important).

    Returns (table, spearman): table has one row per variable; spearman is the
    rank correlation between the two methods (1 = same order).
    """
    contributions = mean_abs_contributions(model, X)
    permutation = permutation_table(model, X, y, n_repeats, scoring, seed)
    table = pd.concat([contributions, permutation], axis=1)
    table["rank_contribution"] = table["mean_abs_contribution"].rank(ascending=False, method="min").astype(int)
    table["rank_permutation"] = table["permutation_mean"].rank(ascending=False, method="min").astype(int)
    table = table.sort_values("rank_contribution")
    table.index.name = "feature"
    spearman = float(table["rank_contribution"].corr(table["rank_permutation"], method="spearman"))
    return table, spearman


def plot_importance_comparison(table, spearman=None, scoring_label="ROC-AUC"):
    """Two bar charts with the variables in the same order, so the rankings can be compared by eye."""
    import matplotlib.pyplot as plt

    from src.plot_style import COLORS, apply_style

    apply_style()
    order = table.sort_values("rank_contribution").index[::-1]  # most important at the top
    labels = [FEATURES[name]["label"] for name in order]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 5.2), sharey=True)
    left.barh(labels, table.loc[order, "mean_abs_contribution"], color=COLORS["model"])
    left.set_title("Per-patient method, averaged")
    left.set_xlabel("Mean |contribution| (log-odds)")

    right.barh(
        labels, table.loc[order, "permutation_mean"], xerr=table.loc[order, "permutation_sd"],
        color=COLORS["comparison"], error_kw={"elinewidth": 1, "ecolor": COLORS["reference"]},
    )
    right.axvline(0, color=COLORS["reference"], linewidth=0.8)
    right.set_title("Permutation importance")
    right.set_xlabel(f"Drop in {scoring_label} when shuffled (mean ± sd)")

    title = "Which variables drive the risk model? (Cleveland test set)"
    if spearman is not None:
        title += f"\nRank agreement between the two methods: Spearman {spearman:.2f}"
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def _as_frame_many(X):
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame with the columns in FEATURE_NAMES.")
    missing = [name for name in FEATURE_NAMES if name not in X.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    return X[FEATURE_NAMES]


def main():
    import joblib

    from src.data_prep import load_clean
    from src.train import MODEL_PATH

    parser = argparse.ArgumentParser(description="Global importance of the risk model on the test set.")
    parser.add_argument("--save", action="store_true", help="save images/importance_comparison.png")
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    _, X_test, _, y_test = load_clean()
    table, spearman = compare_importance(model, X_test, y_test)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 160, "display.max_columns", None):
        print(table)
    print(f"Spearman rank correlation between the two methods: {spearman:.2f}")

    if args.save:
        from src.plot_style import save_figure

        path = save_figure(plot_importance_comparison(table, spearman), "importance_comparison")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
