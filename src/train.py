"""Model training for the heart disease risk calculator.

- ZeroR baseline: every model is compared with it, so we can show that the
  model learns more than "always predict the most common class".
- Draft logistic regression: a quick first model so the app, the
  explanations and the external validation can start. Hyperparameters are
  chosen with 5-fold CV and the tree models are compared next (9-10 Dec).

Run from the repo root, after `python data/download_data.py`:
    python -m src.train          # print the test metrics
    python -m src.train --save   # also write models/risk_model.joblib and models/metrics.json
"""

import argparse
import json
from pathlib import Path

import joblib
import sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.evaluate import evaluate, save_metrics
from src.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES

SEED = 42
TEST_SIZE = 0.25  # docs/interfaces.md, shared settings

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEVELAND_CSV = REPO_ROOT / "data" / "heart_cleveland.csv"
MODELS_DIR = REPO_ROOT / "models"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

# Placeholder cut-offs for the low / medium / high risk bands, so the app can
# already read them from metrics.json. The real ones are chosen on 16 Dec.
PLACEHOLDER_RISK_BANDS = {"low_max": 0.2, "high_min": 0.5}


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
    """Train ZeroR and return its metrics on the test set."""
    model = train_zero_r(X_train, y_train)
    risk = model.predict_proba(X_test)[:, 1]
    return {"model": "zero_r", **evaluate(y_test, risk)}


# ------------------------------------------------------ logistic regression


def build_preprocessor():
    """Imputation, scaling and one-hot encoding, learned from the training data only.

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
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])


def build_logistic_regression():
    """The risk model: preprocessing + logistic regression in one Pipeline.

    Input: a DataFrame with the columns in FEATURE_NAMES, raw units, NaN allowed
    (docs/interfaces.md, section 3). Steps are named "preprocess" and "model".
    """
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
    ])


def train_logistic_regression(X_train, y_train):
    """Fit the logistic regression pipeline on the training data and return it."""
    return build_logistic_regression().fit(X_train[FEATURE_NAMES], y_train)


# ------------------------------------------------------------------ data


def load_split(path=CLEVELAND_CSV):
    """Read the raw Cleveland file and split it into train and test.

    Temporary: used until Damla's data_prep.load_clean() is in main. It gives
    the same split (stratified, test_size=0.25, seed 42; checked on PR 28).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python data/download_data.py` first.")
    df = pd.read_csv(path, na_values="?")
    y = (df["num"] > 0).astype(int).rename("target")
    X = df.drop(columns="num")
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


# ------------------------------------------------------------- metrics.json


def build_metrics_report(model_name, model_metrics, zero_r_metrics, risk_bands=None, note=None):
    """Put together the content of models/metrics.json (docs/interfaces.md, section 4).

    Top level: the risk model's metrics with the agreed keys. Also:
    "zero_r" (the baseline, same keys), "risk_bands", "sklearn_version"
    (risk_model.joblib only loads with this scikit-learn version) and an optional "note".
    """
    report = {"model": model_name, **model_metrics}
    report["zero_r"] = {key: value for key, value in zero_r_metrics.items() if key != "model"}
    report["risk_bands"] = dict(risk_bands or PLACEHOLDER_RISK_BANDS)
    report["sklearn_version"] = sklearn.__version__
    if note:
        report["note"] = note
    return report


def main():
    parser = argparse.ArgumentParser(description="Train ZeroR and the logistic regression, print test metrics.")
    parser.add_argument("--data", default=CLEVELAND_CSV, help="path to heart_cleveland.csv")
    parser.add_argument("--save", action="store_true", help="write models/risk_model.joblib and models/metrics.json")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_split(args.data)
    print(f"Train: {len(y_train)} patients ({y_train.mean():.1%} with heart disease)")
    print(f"Test:  {len(y_test)} patients ({y_test.mean():.1%} with heart disease)")

    zero_r = run_zero_r(X_train, X_test, y_train, y_test)
    model = train_logistic_regression(X_train, y_train)
    lr = evaluate(y_test, model.predict_proba(X_test[FEATURE_NAMES])[:, 1])

    report = build_metrics_report(
        "logistic_regression", lr, zero_r,
        note="Draft: logistic regression with default settings on the raw Cleveland data. "
             "Real version on 11 Dec, calibrated on 15 Dec. Risk bands are placeholders until 16 Dec.",
    )
    print(json.dumps(report, indent=2))

    if args.save:
        MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        save_metrics(report, METRICS_PATH)
        print(f"Saved {MODEL_PATH.relative_to(REPO_ROOT)} and {METRICS_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
