"""Load the Cleveland data and split it into train and test sets.

Steps: read the CSV ("?" -> NaN), turn values that cannot be real into NaN,
make the binary target and split. The three external centres (Hungary,
Switzerland, VA Long Beach) are cleaned with the same rules but not split:
they are only used for external validation.

Imputation, scaling and encoding are not done here; they belong to the
model pipeline (see docs/decisions.md).
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.schema import (
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
)

# Where download_data.py saves the files (data/ in the repository root).
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
CLEVELAND_CSV = DATA_DIR / "heart_cleveland.csv"
EXTERNAL_CSV = {
    "hungary": DATA_DIR / "external" / "heart_hungary.csv",
    "switzerland": DATA_DIR / "external" / "heart_switzerland.csv",
    "va": DATA_DIR / "external" / "heart_va.csv",
}

# 25% of Cleveland is kept for the test; the fixed seed gives the same split every run.
TEST_SIZE = 0.25
RANDOM_STATE = 42


def load_raw(path=CLEVELAND_CSV):
    """Read a downloaded CSV; "?" marks a missing value."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python data/download_data.py` first."
        )
    # the UCI files write a missing value as "?", so pandas reads it as NaN
    return pd.read_csv(path, na_values="?")


def clean_values(df):
    """Turn values that cannot be real measurements into NaN.

    - numeric: outside possible_min / possible_max in schema.py (e.g. chol = 0)
    - categorical: a code that is not one of the options in schema.py
    Unusual but possible values (e.g. chol = 603, oldpeak = -2.6) are kept.
    """
    df = df.copy()  # never change the caller's table
    # numeric columns: a value outside the possible range becomes NaN
    for name in NUMERIC_FEATURES:
        info = FEATURES[name]
        outside = (df[name] < info["possible_min"]) | (df[name] > info["possible_max"])
        if outside.any():
            df.loc[outside, name] = float("nan")
    # categorical columns: a code that is not one of the options becomes NaN
    for name in CATEGORICAL_FEATURES:
        unknown = df[name].notna() & ~df[name].isin(list(FEATURES[name]["options"]))
        if unknown.any():
            df.loc[unknown, name] = float("nan")
    return df


def count_cleaned(raw, cleaned):
    """How many values clean_values() turned into NaN, per column."""
    # missing values after cleaning minus missing values before = values we removed
    added = cleaned[FEATURE_NAMES].isna().sum() - raw[FEATURE_NAMES].isna().sum()
    return added[added > 0].to_dict()


def make_target(df):
    """UCI `num` is 0 (no disease) to 4; we only predict disease yes/no."""
    df = df.copy()
    # 1 = at least one vessel narrowed by more than 50% (num 1–4), 0 = none
    df[TARGET] = (df["num"] > 0).astype(int)
    return df.drop(columns="num")


def load_clean(path=CLEVELAND_CSV):
    """Return X_train, X_test, y_train, y_test (raw units, NaN kept)."""
    # read -> clean with fixed rules -> binary target; nothing is learned from the data here
    df = make_target(clean_values(load_raw(path)))
    X = df[FEATURE_NAMES]
    y = df[TARGET]
    # stratify=y keeps the same disease rate (46%) in the training and the test set
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def load_external(centre, path=None):
    """Return X, y for one external centre: "hungary", "switzerland" or "va".

    Same cleaning as Cleveland, no split. The model is never trained on
    these patients.
    """
    if centre not in EXTERNAL_CSV:
        raise ValueError(f"Unknown centre {centre!r}, choose from {list(EXTERNAL_CSV)}")
    # same cleaning as Cleveland, but the whole centre is returned (no split)
    df = make_target(clean_values(load_raw(path or EXTERNAL_CSV[centre])))
    return df[FEATURE_NAMES], df[TARGET]


# Running this file prints a short check of the data (python -m src.data_prep).
if __name__ == "__main__":
    raw = load_raw()
    print(f"values set to NaN by clean_values: {count_cleaned(raw, clean_values(raw)) or 'none'}")
    X_train, X_test, y_train, y_test = load_clean()
    print(f"train: {X_train.shape}, test: {X_test.shape}")
    print(f"disease rate - train: {y_train.mean():.2f}, test: {y_test.mean():.2f}")
    print(f"missing values in train:\n{X_train.isna().sum()[lambda s: s > 0]}")

    for centre, path in EXTERNAL_CSV.items():
        if not path.exists():
            continue
        raw = load_raw(path)
        X, y = load_external(centre)
        print(f"\n{centre}: {X.shape}, disease rate {y.mean():.2f}")
        print(f"  values set to NaN by clean_values: {count_cleaned(raw, clean_values(raw)) or 'none'}")
