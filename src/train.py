"""Model training for the heart disease risk calculator.

Step 1 (this file today): the ZeroR baseline. Every model we build later
(logistic regression, random forest / gradient boosting, 5-fold stratified CV)
is compared with it, so we can show that the model learns more than
"always predict the most common class".

Run from the repo root, after `python data/download_data.py`:
    python -m src.train
"""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split

from src.evaluate import evaluate

SEED = 42
TEST_SIZE = 0.25  # docs/interfaces.md, shared settings

REPO_ROOT = Path(__file__).resolve().parents[1]
CLEVELAND_CSV = REPO_ROOT / "data" / "heart_cleveland.csv"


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


def load_split(path=CLEVELAND_CSV):
    """Read the raw Cleveland file and split it into train and test.

    Temporary: used until Damla's data_prep.load_clean() is ready, which
    will return the same split (stratified, test_size=0.25, seed 42) with the
    full cleaning. ZeroR ignores the features, so only the target matters here.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python data/download_data.py` first.")
    df = pd.read_csv(path, na_values="?")
    y = (df["num"] > 0).astype(int).rename("target")
    X = df.drop(columns="num")
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def run_zero_r(X_train, X_test, y_train, y_test):
    """Train ZeroR and return its metrics on the test set."""
    model = train_zero_r(X_train, y_train)
    risk = model.predict_proba(X_test)[:, 1]
    return {"model": "zero_r", **evaluate(y_test, risk)}


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the ZeroR baseline.")
    parser.add_argument("--data", default=CLEVELAND_CSV, help="path to heart_cleveland.csv")
    args = parser.parse_args()

    X_train, X_test, y_train, y_test = load_split(args.data)
    print(f"Train: {len(y_train)} patients ({y_train.mean():.1%} with heart disease)")
    print(f"Test:  {len(y_test)} patients ({y_test.mean():.1%} with heart disease)")
    print(json.dumps(run_zero_r(X_train, X_test, y_train, y_test), indent=2))


if __name__ == "__main__":
    main()
