"""Model training for the heart disease risk calculator.

- ZeroR baseline: every model is compared with it, so we can show that the
  model learns more than "always predict the most common class".
- Risk model: logistic regression, the model behind the app.
- Calibration, threshold and risk bands: see CALIBRATION, THRESHOLD and
  RISK_BANDS below; the reasons are in docs/decisions.md.
- Reduced model: the same logistic regression without ca, thal and slope,
  which are missing for most patients outside Cleveland. Used for the
  external validation, next to the full model.
- Comparison: random forest and gradient boosting, only to check whether a
  more complex model would do better.
- Settings and models are compared with 5-fold stratified cross-validation
  on the training set only. Only ZeroR and the risk model are scored on the test set.

Run from the repo root, after `python data/download_data.py`:
    python -m src.train            # print the test metrics
    python -m src.train --cv       # also print 5-fold CV results on the training set
    python -m src.train --compare  # also tune and compare all models (about half a minute)
    python -m src.train --subgroups  # also subgroup metrics with bootstrap CIs
    python -m src.train --save     # also write the files in models/
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_prep import CLEVELAND_CSV, load_clean
from src.evaluate import (
    DEFAULT_THRESHOLD,
    METRIC_KEYS,
    bootstrap_metrics,
    calibration_summary,
    evaluate,
    risk_band_table,
    save_metrics,
)
from src.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES

SEED = 42
N_FOLDS = 5

# Regularisation strength of the risk model, chosen by compare_models()
# (5-fold CV on the training set, Brier score). See models/model_comparison.json.
LOGISTIC_C = 0.3
LOGISTIC_C_REDUCED = 0.3  # same procedure, for the reduced model

# Left out of the reduced model: imaging tests (fluoroscopy, thallium scan) and
# the ST slope, missing for most patients in Hungary, Switzerland and VA.
REDUCED_DROP = ("ca", "thal", "slope")
REDUCED_FEATURES = [name for name in FEATURE_NAMES if name not in REDUCED_DROP]

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.json"
REDUCED_MODEL_PATH = MODELS_DIR / "risk_model_reduced.joblib"
CALIBRATION_PATH = MODELS_DIR / "calibration.json"
SUBGROUP_PATH = MODELS_DIR / "subgroup_metrics.json"

# Calibration (15 Dec): Platt scaling did not lower the CV Brier score, so the
# logistic regression is used as it is (see models/calibration.json).
CALIBRATION = "none"

# Threshold (16 Dec). We count a missed patient with heart disease (false
# negative) as 3 times as harmful as an unnecessary further test (false
# positive). For well-calibrated risks the threshold with the lowest expected
# harm is then 1 / (1 + 3) = 0.25.
FN_COST_RATIO = 3
THRESHOLD = 1 / (1 + FN_COST_RATIO)

# Risk bands shown in the app: low below the threshold; high from 0.75, where a
# patient would be flagged even if a false alarm were 3 times as harmful as a
# miss (the same rule turned around); medium in between.
RISK_BANDS = {"low_max": THRESHOLD, "high_min": FN_COST_RATIO / (1 + FN_COST_RATIO)}


# ------------------------------------------------------------------ ZeroR


def build_zero_r():
    """ZeroR: ignores every feature and always predicts the majority class.

    strategy="prior" predicts the same class as "most_frequent", but
    predict_proba() returns the class shares seen in the training data
    (as Weka's ZeroR does) instead of a hard 0 / 1. That gives a fair
    baseline for the probability metrics (Brier, ROC-AUC).
    """
    return DummyClassifier(strategy="prior")


def train_zero_r(X_train, y_train):
    """Fit the ZeroR baseline on the training data and return it."""
    return build_zero_r().fit(X_train, y_train)


def run_zero_r(X_train, X_test, y_train, y_test):
    """Train ZeroR and return its metrics on the test set.

    ZeroR always answers with the most common class, so its labels come from
    0.5 (which class is more likely), not from the risk model's THRESHOLD:
    its constant risk of 46% is above 0.25 and would turn "always no disease"
    into "always disease".
    """
    model = train_zero_r(X_train, y_train)
    risk = model.predict_proba(X_test)[:, 1]
    return {"model": "zero_r", **evaluate(y_test, risk, DEFAULT_THRESHOLD)}


# ------------------------------------------------------ logistic regression


def build_preprocessor(features=FEATURE_NAMES):
    """Imputation, scaling and one-hot encoding, learned from the training data only.

    Only the columns in `features` are used; any other column of the input is
    ignored (that is how the reduced model leaves out ca, thal and slope).

    Numeric: missing -> training median, then standardised (mean 0, sd 1),
    so the logistic regression coefficients are comparable (explain.py uses them).
    Categorical: missing -> most frequent training value, then one-hot.
    A category code never seen in training gives all zeros instead of an error.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, [name for name in NUMERIC_FEATURES if name in features]),
        ("categorical", categorical, [name for name in CATEGORICAL_FEATURES if name in features]),
    ])


def build_logistic_regression():
    """The risk model: preprocessing + logistic regression in one Pipeline.

    Input: a DataFrame with the columns in FEATURE_NAMES, raw units, NaN allowed
    (docs/interfaces.md, section 3). Steps are named "preprocess" and "model".
    """
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(C=LOGISTIC_C, max_iter=1000, random_state=SEED)),
    ])


def train_logistic_regression(X_train, y_train):
    """Fit the logistic regression pipeline on the training data and return it."""
    return build_logistic_regression().fit(X_train[FEATURE_NAMES], y_train)


def build_reduced_logistic_regression():
    """Logistic regression without ca, thal and slope, same steps as the risk model.

    Takes the same input as the risk model (all FEATURE_NAMES columns, NaN
    allowed) and ignores the three dropped columns, so the external centres can
    be scored with both models from one table (docs/interfaces.md, section 3).
    """
    return Pipeline([
        ("preprocess", build_preprocessor(REDUCED_FEATURES)),
        ("model", LogisticRegression(C=LOGISTIC_C_REDUCED, max_iter=1000, random_state=SEED)),
    ])


def calibrate(pipeline):
    """Same pipeline with Platt (sigmoid) calibration around the logistic regression.

    The calibrator is learned from 5-fold out-of-fold predictions on the training
    data; the logistic regression itself is then refitted on all of it
    (ensemble=False), so there is still exactly one set of coefficients.
    explain.py reads that logistic regression, i.e. the log-odds before calibration.
    Sigmoid, not isotonic: 227 patients are too few for a step function.
    """
    return Pipeline([
        ("preprocess", clone(pipeline.named_steps["preprocess"])),
        ("model", CalibratedClassifierCV(clone(pipeline.named_steps["model"]), method="sigmoid",
                                         cv=make_folds(), ensemble=False)),
    ])


def train_reduced_logistic_regression(X_train, y_train):
    """Fit the reduced model on the training data and return it."""
    return build_reduced_logistic_regression().fit(X_train[FEATURE_NAMES], y_train)


# ------------------------------------------------------------ tree models


def build_random_forest():
    """Random forest with the same preprocessing. Only used for comparison."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=300, random_state=SEED)),
    ])


def build_gradient_boosting():
    """Gradient boosting with the same preprocessing. Only used for comparison."""
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", GradientBoostingClassifier(random_state=SEED)),
    ])


# ----------------------------------------------------- cross-validation


def make_folds(n_splits=N_FOLDS):
    """Stratified folds: every fold keeps the share of patients with heart disease."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)


def cross_validate(estimator, X_train, y_train, n_splits=N_FOLDS, threshold=0.5):
    """5-fold stratified CV on the training data only.

    Each fold fits a fresh copy of `estimator` (the whole Pipeline, so imputation
    and scaling are learned again inside every fold: no leakage) and scores the
    held-out part with evaluate().

    Returns a dict:
    - "folds": the metrics of every fold
    - "mean" / "std": average and spread over the folds (NaN folds skipped)
    - "oof_risk": out-of-fold risk for every training patient, in the order of
      X_train. Used later for calibration and the subgroup results (17 Dec),
      where the test set is too small.
    """
    X = X_train[FEATURE_NAMES].reset_index(drop=True)
    y = pd.Series(np.asarray(y_train), name="target")
    oof_risk = np.full(len(y), np.nan)
    folds = []

    for train_idx, val_idx in make_folds(n_splits).split(X, y):
        model = clone(estimator).fit(X.iloc[train_idx], y.iloc[train_idx])
        risk = model.predict_proba(X.iloc[val_idx])[:, 1]
        oof_risk[val_idx] = risk
        folds.append(evaluate(y.iloc[val_idx], risk, threshold))

    summary_keys = [key for key in METRIC_KEYS if key not in ("threshold", "n_test")]
    table = pd.DataFrame(folds)[summary_keys]
    return {
        "folds": folds,
        "mean": table.mean(skipna=True).to_dict(),
        "std": table.std(ddof=1, skipna=True).to_dict(),
        "oof_risk": oof_risk,
    }


def format_cv(name, result):
    """One readable line per metric: mean ± sd over the folds."""
    lines = [f"{name} ({len(result['folds'])}-fold CV on the training set)"]
    for key, mean in result["mean"].items():
        sd = result["std"][key]
        value = "  n/a" if np.isnan(mean) else f"{mean:.3f} ± {sd:.3f}"
        lines.append(f"  {key:<12} {value}")
    return "\n".join(lines)


# ------------------------------------------------------ model comparison

# Settings tried for each model. The grids are small on purpose: with 227
# training patients a large search mostly finds noise.
MODEL_GRIDS = {
    "logistic_regression": (build_logistic_regression, {
        "model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
    }),
    "logistic_regression_reduced": (build_reduced_logistic_regression, {
        "model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0],
    }),
    "random_forest": (build_random_forest, {
        "model__max_depth": [3, 5, None],
        "model__min_samples_leaf": [1, 5, 10],
    }),
    "gradient_boosting": (build_gradient_boosting, {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [1, 2, 3],
    }),
}


def tune(name, X_train, y_train, grids=None):
    """Pick the settings of one model with 5-fold CV on the training set.

    The Brier score decides, because the app shows the risk as a percentage:
    the probability itself has to be good, not only the ranking (ROC-AUC).
    Returns the unfitted pipeline with the best settings, and those settings.
    """
    build, grid = (grids or MODEL_GRIDS)[name]
    search = GridSearchCV(build(), grid, scoring="neg_brier_score", cv=make_folds(), refit=False)
    search.fit(X_train[FEATURE_NAMES], y_train)
    return build().set_params(**search.best_params_), search.best_params_


def compare_models(X_train, y_train, grids=None):
    """Tune every model, then score ZeroR and the tuned models on the same folds.

    Uses the training set only. The scores of the tuned models are slightly
    optimistic, because the same folds chose the settings.
    Returns {model name: {"settings", "mean", "std"}}.
    """
    grids = grids or MODEL_GRIDS
    candidates = {"zero_r": (build_zero_r(), {})}
    for name in grids:
        candidates[name] = tune(name, X_train, y_train, grids)

    results = {}
    for name, (estimator, settings) in candidates.items():
        cv = cross_validate(estimator, X_train, y_train)
        results[name] = {
            "settings": {key.removeprefix("model__"): value for key, value in settings.items()},
            "mean": cv["mean"],
            "std": cv["std"],
        }
    return results


def format_comparison(results):
    """Table with one row per model: mean ± sd over the folds."""
    keys = ("brier", "roc_auc", "sensitivity", "specificity")
    lines = [f"{'5-fold CV, training set':<30}" + "".join(f"{key:>17}" for key in keys)]
    for name, result in results.items():
        cells = "".join(f"{result['mean'][k]:>9.3f} ± {result['std'][k]:.3f}" for k in keys)
        lines.append(f"{name:<30}{cells}  {result['settings'] or ''}")
    return "\n".join(lines)


# ------------------------------------------------------------ calibration


def compare_calibration(X_train, y_train):
    """Out-of-fold check of calibration, with and without Platt scaling.

    For the full and the reduced model: CV Brier score (mean, sd) and the
    calibration of the out-of-fold risks of all training patients. Platt scaling
    is used only if it lowers the CV Brier score.
    """
    results = {}
    for name, build in (("logistic_regression", build_logistic_regression),
                        ("logistic_regression_reduced", build_reduced_logistic_regression)):
        results[name] = {}
        for method, estimator in (("none", build()), ("sigmoid", calibrate(build()))):
            cv = cross_validate(estimator, X_train, y_train)
            results[name][method] = {
                "brier_mean": cv["mean"]["brier"],
                "brier_std": cv["std"]["brier"],
                "oof_calibration": calibration_summary(y_train, cv["oof_risk"]),
            }
        better = results[name]["sigmoid"]["brier_mean"] < results[name]["none"]["brier_mean"]
        results[name]["chosen"] = "sigmoid" if better else "none"
    return results


def out_of_fold_summary(build, X_train, y_train, threshold=THRESHOLD, bands=None):
    """Calibration, metrics at the threshold and risk-band rates of the out-of-fold risks."""
    oof = cross_validate(build(), X_train, y_train)["oof_risk"]
    return {
        "metrics": evaluate(y_train, oof, threshold),
        "calibration": calibration_summary(y_train, oof),
        "risk_bands": risk_band_table(y_train, oof, bands or RISK_BANDS),
    }


# -------------------------------------------------------------- subgroups

AGE_CUT = 55
SUBGROUPS = {
    "women": lambda X: X["sex"] == 0,
    "men": lambda X: X["sex"] == 1,
    f"age_under_{AGE_CUT}": lambda X: X["age"] < AGE_CUT,
    f"age_{AGE_CUT}_and_over": lambda X: X["age"] >= AGE_CUT,
}


def subgroup_metrics(X, y, risk, threshold=THRESHOLD, n_boot=2000):
    """Metrics with 95% bootstrap CIs for every subgroup in SUBGROUPS, plus all patients.

    Meant for the out-of-fold risks of the training set: with ~20 women in
    the test set, test-set subgroups would be far too small.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y), name="target")
    risk = np.asarray(risk)
    groups = {"all": pd.Series(True, index=X.index), **{name: rule(X) for name, rule in SUBGROUPS.items()}}
    results = {}
    for name, mask in groups.items():
        mask = mask.to_numpy()
        results[name] = {
            "n": int(mask.sum()),
            "n_disease": int(y[mask].sum()),
            **bootstrap_metrics(y[mask], risk[mask], threshold, n_boot=n_boot),
        }
    return results


def format_subgroups(results):
    """Table: one row per group, value [95% CI] for ROC-AUC, sensitivity and specificity."""
    def cell(metric):
        return f"{metric['value']:.2f} [{metric['low']:.2f}–{metric['high']:.2f}]"
    lines = [f"{'group':<17}{'n':>5}{'disease':>9}  {'ROC-AUC':<19}{'sensitivity':<19}{'specificity':<19}"]
    for name, r in results.items():
        lines.append(f"{name:<17}{r['n']:>5}{r['n_disease']:>9}  {cell(r['roc_auc']):<19}"
                     f"{cell(r['sensitivity']):<19}{cell(r['specificity']):<19}")
    return "\n".join(lines)


# ------------------------------------------------------------- metrics.json


def build_metrics_report(model_name, model_metrics, zero_r_metrics, risk_bands=None, note=None,
                         reduced_metrics=None):
    """Put together the content of models/metrics.json (docs/interfaces.md, section 4).

    Top level: the risk model's metrics with the agreed keys. Also:
    "zero_r" (the baseline, same keys), "reduced" (the reduced model, same keys),
    "risk_bands", "sklearn_version"
    (risk_model.joblib only loads with this scikit-learn version) and an optional "note".
    """
    report = {"model": model_name, **model_metrics}
    report["zero_r"] = {key: value for key, value in zero_r_metrics.items() if key != "model"}
    if reduced_metrics is not None:
        report["reduced"] = {key: value for key, value in reduced_metrics.items() if key != "model"}
    report["risk_bands"] = dict(risk_bands or RISK_BANDS)
    report["sklearn_version"] = sklearn.__version__
    if note:
        report["note"] = note
    return report


def main():
    parser = argparse.ArgumentParser(description="Train ZeroR and the logistic regression, print CV and test metrics.")
    parser.add_argument("--data", default=CLEVELAND_CSV, help="path to heart_cleveland.csv")
    parser.add_argument("--save", action="store_true", help="write risk_model.joblib, risk_model_reduced.joblib "
                        "and metrics.json "
                        "(with --compare also model_comparison.json) to models/")
    parser.add_argument("--compare", action="store_true", help="also tune and compare all models with CV")
    parser.add_argument("--cv", action="store_true", help="also run 5-fold stratified CV on the training set")
    parser.add_argument("--subgroups", action="store_true", help="also compute subgroup metrics (out-of-fold, bootstrap CIs)")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_clean(args.data)
    print(f"Train: {len(y_train)} patients ({y_train.mean():.1%} with heart disease)")
    print(f"Test:  {len(y_test)} patients ({y_test.mean():.1%} with heart disease)")

    if args.cv:
        print(format_cv("ZeroR", cross_validate(build_zero_r(), X_train, y_train)))
        print(format_cv("Logistic regression", cross_validate(build_logistic_regression(), X_train, y_train)))

    if args.compare:
        comparison = compare_models(X_train, y_train)
        print(format_comparison(comparison))

    if args.compare:
        calibration = compare_calibration(X_train, y_train)
        for name, result in calibration.items():
            print(f"{name}: CV Brier without calibration {result['none']['brier_mean']:.4f}, "
                  f"with Platt scaling {result['sigmoid']['brier_mean']:.4f} -> {result['chosen']}")

    zero_r = run_zero_r(X_train, X_test, y_train, y_test)
    model = train_logistic_regression(X_train, y_train)
    risk = model.predict_proba(X_test[FEATURE_NAMES])[:, 1]
    lr = evaluate(y_test, risk, THRESHOLD)
    reduced_model = train_reduced_logistic_regression(X_train, y_train)
    reduced_risk = reduced_model.predict_proba(X_test[FEATURE_NAMES])[:, 1]
    reduced = evaluate(y_test, reduced_risk, THRESHOLD)

    report = build_metrics_report(
        "logistic_regression", lr, zero_r, reduced_metrics=reduced,
        note=f"Logistic regression, C = {LOGISTIC_C} chosen with 5-fold CV on the training set. "
             f"Reduced model (no ca, thal, slope): C = {LOGISTIC_C_REDUCED}. "
             f"No extra calibration (Platt scaling did not lower the CV Brier score). "
             f"Threshold {THRESHOLD:g}: a missed patient counts {FN_COST_RATIO}x as harmful as a false alarm.",
    )
    oof = out_of_fold_summary(build_logistic_regression, X_train, y_train)
    if args.subgroups:
        oof_risk = cross_validate(build_logistic_regression(), X_train, y_train)["oof_risk"]
        subgroups = subgroup_metrics(X_train, y_train, oof_risk)
        print(format_subgroups(subgroups))
    report["calibration"] = {
        "method": CALIBRATION,
        "test": calibration_summary(y_test, risk),
        "cv_out_of_fold": oof["calibration"],
    }
    report["risk_band_rates"] = {
        "test": risk_band_table(y_test, risk, RISK_BANDS),
        "cv_out_of_fold": oof["risk_bands"],
    }
    print(json.dumps(report, indent=2))

    if args.save:
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(reduced_model, REDUCED_MODEL_PATH)
        save_metrics(report, METRICS_PATH)
        for path in (MODEL_PATH, REDUCED_MODEL_PATH, METRICS_PATH):
            print(f"Saved {path.relative_to(REPO_ROOT)}")
        if args.subgroups:
            save_metrics(subgroups, SUBGROUP_PATH)
            print(f"Saved {SUBGROUP_PATH.relative_to(REPO_ROOT)}")
        if args.compare:
            save_metrics(comparison, COMPARISON_PATH)
            save_metrics(calibration, CALIBRATION_PATH)
            for path in (COMPARISON_PATH, CALIBRATION_PATH):
                print(f"Saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
