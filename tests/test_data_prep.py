"""Tests for src/data_prep.py.

Most tests use a small hand-made CSV written to a temporary folder, so they
run without the data. The last group checks the real files and is skipped
when data/download_data.py has not been run.

Run from the repo root:
    python -m pytest tests/test_data_prep.py
"""

import numpy as np
import pandas as pd
import pytest

from src import data_prep as dp
from src.schema import FEATURE_NAMES, FEATURES, NUMERIC_FEATURES, TARGET

# One realistic patient (first row of the Cleveland file).
PATIENT = {
    "age": 63.0, "sex": 1.0, "cp": 1.0, "trestbps": 145.0, "chol": 233.0,
    "fbs": 1.0, "restecg": 2.0, "thalach": 150.0, "exang": 0.0, "oldpeak": 2.3,
    "slope": 3.0, "ca": 0.0, "thal": 6.0, "num": 0,
}


def make_df(changes):
    """One row per dict in `changes`, each a copy of PATIENT with some values changed."""
    return pd.DataFrame([{**PATIENT, **c} for c in changes])


def write_csv(path, n=100, disease_share=0.4, missing_ca=3, seed=0):
    """Write a small Cleveland-like CSV the way download_data.py does ("?" = missing)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        row = dict(PATIENT)
        row["age"] = float(rng.integers(30, 77))
        row["chol"] = float(rng.integers(150, 400))
        row["num"] = int(rng.integers(1, 5)) if i < n * disease_share else 0
        rows.append(row)
    df = pd.DataFrame(rows)[FEATURE_NAMES + ["num"]].astype(object)
    df.loc[: missing_ca - 1, "ca"] = "?"
    df.to_csv(path, index=False)
    return path


# ------------------------------------------------------------ clean_values

def test_impossible_numeric_values_become_nan():
    df = dp.clean_values(make_df([{"chol": 0}, {"trestbps": 0}, {"age": 150}]))
    assert np.isnan(df.loc[0, "chol"])
    assert np.isnan(df.loc[1, "trestbps"])
    assert np.isnan(df.loc[2, "age"])


def test_unusual_but_real_values_are_kept():
    # chol 603 (Hungary) and negative oldpeak (ST elevation, Switzerland/VA) are real
    df = dp.clean_values(make_df([{"chol": 603}, {"oldpeak": -2.6}]))
    assert df.loc[0, "chol"] == 603
    assert df.loc[1, "oldpeak"] == -2.6


def test_limits_of_possible_range_are_kept():
    for name in NUMERIC_FEATURES:
        low, high = FEATURES[name]["possible_min"], FEATURES[name]["possible_max"]
        df = dp.clean_values(make_df([{name: low}, {name: high}]))
        assert df[name].tolist() == [low, high], name


def test_unknown_category_codes_become_nan():
    df = dp.clean_values(make_df([{"cp": 5}, {"thal": 5}, {"sex": 2}]))
    assert np.isnan(df.loc[0, "cp"])
    assert np.isnan(df.loc[1, "thal"])
    assert np.isnan(df.loc[2, "sex"])


def test_valid_rows_and_existing_nan_are_unchanged():
    raw = make_df([{}, {"ca": np.nan}])
    df = dp.clean_values(raw)
    pd.testing.assert_frame_equal(df, raw)


def test_clean_values_does_not_change_its_input():
    raw = make_df([{"chol": 0}])
    dp.clean_values(raw)
    assert raw.loc[0, "chol"] == 0


def test_count_cleaned():
    raw = make_df([{"chol": 0}, {"chol": 0, "cp": 9}, {"ca": np.nan}])
    assert dp.count_cleaned(raw, dp.clean_values(raw)) == {"cp": 1, "chol": 2}


# ------------------------------------------------------------- make_target

def test_target_is_binary_and_num_is_dropped():
    df = dp.make_target(make_df([{"num": n} for n in range(5)]))
    assert df[TARGET].tolist() == [0, 1, 1, 1, 1]
    assert "num" not in df.columns


# ---------------------------------------------------------------- load_raw

def test_missing_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        dp.load_raw(tmp_path / "nothing.csv")


def test_question_mark_is_read_as_nan(tmp_path):
    df = dp.load_raw(write_csv(tmp_path / "c.csv", missing_ca=3))
    assert df["ca"].isna().sum() == 3


# -------------------------------------------------------------- load_clean

@pytest.fixture
def split(tmp_path):
    return dp.load_clean(write_csv(tmp_path / "c.csv"))


def test_split_sizes_and_columns(split):
    X_train, X_test, y_train, y_test = split
    assert len(X_train) == 75 and len(X_test) == 25
    assert list(X_train.columns) == FEATURE_NAMES
    assert y_train.name == TARGET


def test_no_patient_in_both_train_and_test(split):
    X_train, X_test, _, _ = split
    assert set(X_train.index).isdisjoint(X_test.index)


def test_split_is_stratified(split):
    _, _, y_train, y_test = split
    assert y_train.mean() == pytest.approx(0.4, abs=0.02)
    assert y_test.mean() == pytest.approx(0.4, abs=0.02)


def test_split_is_the_same_every_time(tmp_path):
    path = write_csv(tmp_path / "c.csv")
    first, second = dp.load_clean(path), dp.load_clean(path)
    for a, b in zip(first, second):
        pd.testing.assert_index_equal(a.index, b.index)


def test_values_stay_in_raw_units_and_nan_is_kept(tmp_path):
    # no scaling or imputation here; that happens inside the model pipeline
    path = write_csv(tmp_path / "c.csv", missing_ca=3)
    raw = dp.load_raw(path)
    X_train, X_test, _, _ = dp.load_clean(path)
    X = pd.concat([X_train, X_test]).sort_index()
    pd.testing.assert_series_equal(X["chol"], raw["chol"], check_names=False)
    assert X["ca"].isna().sum() == 3


# ----------------------------------------------------------- load_external

def test_unknown_centre_gives_an_error():
    with pytest.raises(ValueError, match="hungary"):
        dp.load_external("germany")


def test_external_centre_is_cleaned_but_not_split(tmp_path):
    path = write_csv(tmp_path / "ext.csv", n=40)
    df = pd.read_csv(path)
    df["chol"] = 0  # like Switzerland: cholesterol recorded as 0 for everyone
    df.to_csv(path, index=False)
    X, y = dp.load_external("switzerland", path=path)
    assert len(X) == 40 and len(y) == 40
    assert X["chol"].isna().all()
    assert list(X.columns) == FEATURE_NAMES


# -------------------------------------------- real data (skipped if missing)

needs_data = pytest.mark.skipif(
    not dp.CLEVELAND_CSV.exists() or not all(p.exists() for p in dp.EXTERNAL_CSV.values()),
    reason="run python data/download_data.py first",
)


@needs_data
def test_real_cleveland_split():
    X_train, X_test, y_train, y_test = dp.load_clean()
    assert (len(X_train), len(X_test)) == (227, 76)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.02)
    raw = dp.load_raw()
    assert dp.count_cleaned(raw, dp.clean_values(raw)) == {}


@needs_data
@pytest.mark.parametrize(
    "centre, rows, cleaned",
    [
        ("hungary", 294, {}),
        ("switzerland", 123, {"chol": 123}),
        ("va", 200, {"trestbps": 1, "chol": 49}),
    ],
)
def test_real_external_centres(centre, rows, cleaned):
    X, y = dp.load_external(centre)
    assert len(X) == rows
    raw = dp.load_raw(dp.EXTERNAL_CSV[centre])
    assert dp.count_cleaned(raw, dp.clean_values(raw)) == cleaned
