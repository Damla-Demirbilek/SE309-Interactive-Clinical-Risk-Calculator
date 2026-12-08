"""Load the Cleveland data and split it into train and test sets.

Draft version: reads the CSV, turns "?" into NaN, makes the binary target
and splits. Removing impossible values and checking category codes come in
the next version (Dec 9).

Imputation, scaling and encoding are not done here; they belong to the
model pipeline (see docs/decisions.md).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import FEATURE_NAMES, TARGET

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CLEVELAND_CSV = DATA_DIR / "heart_cleveland.csv"

TEST_SIZE = 0.25
RANDOM_STATE = 42


def load_raw(path=CLEVELAND_CSV):
    """Read a downloaded CSV; "?" marks a missing value."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python data/download_data.py` first."
        )
    return pd.read_csv(path, na_values="?")


def make_target(df):
    """UCI `num` is 0 (no disease) to 4; we only predict disease yes/no."""
    df = df.copy()
    df[TARGET] = (df["num"] > 0).astype(int)
    return df.drop(columns="num")


def load_clean(path=CLEVELAND_CSV):
    """Return X_train, X_test, y_train, y_test (raw units, NaN kept)."""
    df = make_target(load_raw(path))
    X = df[FEATURE_NAMES]
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_clean()
    print(f"train: {X_train.shape}, test: {X_test.shape}")
    print(f"disease rate - train: {y_train.mean():.2f}, test: {y_test.mean():.2f}")
    print(f"missing values in train:\n{X_train.isna().sum()[lambda s: s > 0]}")
