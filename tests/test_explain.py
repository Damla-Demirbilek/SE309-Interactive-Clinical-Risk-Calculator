"""Tests for src/explain.py with a small toy model (no data download needed).

The toy model has the same structure as the risk model in src/train.py:
median imputation + scaling for numeric variables, most-frequent imputation +
one-hot for categorical ones, then logistic regression.
"""

import math
from pathlib import Path

import numpy as np
import joblib
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.explain import (
    compare_importance,
    explain,
    log_odds_parts,
    mean_abs_contributions,
    permutation_table,
    plot_contributions,
    plot_importance_comparison,
    top_contributions,
)
from src.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, FEATURES, NUMERIC_FEATURES

# A made-up patient (not real data), used in every test.
PATIENT = {
    "age": 61, "sex": 1, "cp": 4, "trestbps": 150, "chol": 280, "fbs": 0,
    "restecg": 2, "thalach": 120, "exang": 1, "oldpeak": 2.3, "slope": 2,
    "ca": 2, "thal": 7,
}


def _toy_data(n=200, seed=0):
    """Random patients inside the form ranges; risk rises with age, oldpeak and exang."""
    rng = np.random.default_rng(seed)
    data = {}
    for name in NUMERIC_FEATURES:
        info = FEATURES[name]
        data[name] = rng.uniform(info["min"], info["max"], n)
    for name in CATEGORICAL_FEATURES:
        data[name] = rng.choice(list(FEATURES[name]["options"]), n)
    X = pd.DataFrame(data)[FEATURE_NAMES]
    score = 0.08 * (X["age"] - 55) + 0.8 * X["oldpeak"] + 1.5 * X["exang"] - 1.5
    y = (score + rng.normal(0, 1, n) > 0).astype(int)
    return X, y


def _pipeline(classifier):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocess = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ])
    return Pipeline([("preprocess", preprocess), ("model", classifier)])


@pytest.fixture(scope="module")
def toy_model():
    X, y = _toy_data()
    return _pipeline(LogisticRegression(max_iter=1000, random_state=42)).fit(X, y)


def _frame(patient=PATIENT):
    return pd.DataFrame([patient])[FEATURE_NAMES]


def test_one_contribution_per_feature(toy_model):
    contributions = explain(toy_model, _frame())
    assert set(contributions) == set(FEATURE_NAMES)
    assert all(isinstance(value, float) for value in contributions.values())


def test_sorted_by_absolute_size(toy_model):
    sizes = [abs(value) for value in explain(toy_model, _frame()).values()]
    assert sizes == sorted(sizes, reverse=True)


def test_contributions_add_up_to_log_odds(toy_model):
    """intercept + sum of contributions = the model's log-odds (before calibration)."""
    intercept, contributions = log_odds_parts(toy_model, _frame())
    log_odds = toy_model.decision_function(_frame())[0]
    assert intercept + sum(contributions.values()) == pytest.approx(log_odds, abs=1e-9)

    risk = toy_model.predict_proba(_frame())[0, 1]
    assert 1 / (1 + math.exp(-log_odds)) == pytest.approx(risk, abs=1e-9)


def test_dict_and_dataframe_give_the_same_result(toy_model):
    assert explain(toy_model, PATIENT) == explain(toy_model, _frame())


def test_average_numeric_value_contributes_nothing(toy_model):
    """A numeric value equal to the training mean is 0 after scaling, so its contribution is 0."""
    scaler = toy_model.named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"]
    patient = dict(PATIENT, age=float(scaler.mean_[NUMERIC_FEATURES.index("age")]))
    assert explain(toy_model, patient)["age"] == pytest.approx(0.0, abs=1e-12)


def test_direction_follows_the_data(toy_model):
    """In the toy data risk rises with oldpeak and exang, so a high oldpeak and exang = 1 raise it."""
    contributions = explain(toy_model, PATIENT)
    assert contributions["oldpeak"] > 0
    assert contributions["exang"] > 0
    low = explain(toy_model, dict(PATIENT, oldpeak=-1.0, exang=0))
    assert low["oldpeak"] < 0
    assert low["exang"] < contributions["exang"]


def test_missing_values_are_allowed(toy_model):
    patient = dict(PATIENT, chol=np.nan, ca=np.nan, thal=np.nan)
    intercept, contributions = log_odds_parts(toy_model, patient)
    assert all(np.isfinite(value) for value in contributions.values())
    log_odds = toy_model.decision_function(pd.DataFrame([patient])[FEATURE_NAMES])[0]
    assert intercept + sum(contributions.values()) == pytest.approx(log_odds, abs=1e-9)


def test_calibrated_model_uses_the_log_odds_before_calibration():
    X, y = _toy_data()
    calibrated = _pipeline(
        CalibratedClassifierCV(LogisticRegression(max_iter=1000), method="sigmoid", cv=3, ensemble=False)
    ).fit(X, y)
    intercept, contributions = log_odds_parts(calibrated, PATIENT)
    inner = calibrated.named_steps["model"].calibrated_classifiers_[0].estimator
    x = calibrated.named_steps["preprocess"].transform(_frame())
    assert intercept + sum(contributions.values()) == pytest.approx(inner.decision_function(x)[0], abs=1e-9)


def test_top_contributions():
    contributions = {"a": 0.1, "b": -2.0, "c": 0.5, "d": 1.0, "e": -0.2, "f": 0.0}
    assert list(top_contributions(contributions, n=3)) == ["b", "d", "c"]
    assert len(top_contributions(contributions)) == 5


@pytest.mark.parametrize(
    "patient, error",
    [
        (pd.concat([_frame(), _frame()]), ValueError),                      # two patients
        ({k: v for k, v in PATIENT.items() if k != "age"}, ValueError),     # a column missing
        ([PATIENT], TypeError),                                             # not a dict / DataFrame
    ],
)
def test_bad_patient_raises(toy_model, patient, error):
    with pytest.raises(error):
        explain(toy_model, patient)


def test_model_without_the_expected_steps_raises():
    X, y = _toy_data()
    with pytest.raises(TypeError):
        explain(LogisticRegression(max_iter=5000).fit(X, y), PATIENT)


# ------------------------------------------------------- the real saved model

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "risk_model.joblib"


@pytest.fixture(scope="module")
def real_model():
    if not MODEL_PATH.exists():
        pytest.skip("models/risk_model.joblib not in this branch yet")
    return joblib.load(MODEL_PATH)


def test_real_model_contributions_add_up_to_log_odds(real_model):
    """The check from the plan (12-13 Dec): intercept + contributions = log-odds before calibration."""
    for patient in (PATIENT, dict(PATIENT, age=45, sex=0, cp=3, ca=0, thal=3, exang=0, oldpeak=0.0),
                    dict(PATIENT, chol=np.nan, ca=np.nan)):
        intercept, contributions = log_odds_parts(real_model, patient)
        assert set(contributions) == set(FEATURE_NAMES)
        frame = pd.DataFrame([patient])[FEATURE_NAMES]
        log_odds = intercept + sum(contributions.values())
        if not hasattr(real_model.named_steps["model"], "calibrated_classifiers_"):
            assert 1 / (1 + math.exp(-log_odds)) == pytest.approx(real_model.predict_proba(frame)[0, 1], abs=1e-9)


def test_real_model_low_and_high_risk_patients_point_the_right_way(real_model):
    """Made-up patients: the high-risk one gets mostly positive contributions, the low-risk one mostly negative."""
    low = dict(PATIENT, age=40, sex=0, cp=3, trestbps=120, chol=200, thalach=175, exang=0,
               oldpeak=0.0, slope=1, ca=0, thal=3)
    high_sum = sum(explain(real_model, PATIENT).values())
    low_sum = sum(explain(real_model, low).values())
    assert high_sum > 0 > low_sum


# ------------------------------------------------------- global importance


def test_mean_abs_contributions_is_the_average_of_explain(toy_model):
    X, _ = _toy_data(n=20, seed=1)
    table = mean_abs_contributions(toy_model, X)
    by_hand = {f: np.mean([abs(explain(toy_model, X.iloc[[i]])[f]) for i in range(len(X))]) for f in FEATURE_NAMES}
    for feature in FEATURE_NAMES:
        assert table[feature] == pytest.approx(by_hand[feature], abs=1e-12)
    assert list(table) == sorted(table, reverse=True)


def test_permutation_finds_the_variables_that_drive_the_toy_data(toy_model):
    X, y = _toy_data(n=300, seed=2)
    table = permutation_table(toy_model, X, y, n_repeats=10)
    assert list(table.columns) == ["permutation_mean", "permutation_sd"]
    assert set(table.index) == set(FEATURE_NAMES)
    assert set(table.index[:3]) >= {"oldpeak", "exang"}      # the toy outcome depends on these
    assert table.loc["chol", "permutation_mean"] < 0.02       # and not on this one


def test_compare_importance_ranks_and_agreement(toy_model):
    X, y = _toy_data(n=300, seed=3)
    table, spearman = compare_importance(toy_model, X, y, n_repeats=10)
    assert sorted(table["rank_contribution"]) == list(range(1, 14))
    assert -1 <= spearman <= 1
    assert spearman > 0.3        # on the toy data both methods should broadly agree


def test_plot_importance_comparison(toy_model):
    import matplotlib

    matplotlib.use("Agg")
    X, y = _toy_data(n=150, seed=4)
    table, spearman = compare_importance(toy_model, X, y, n_repeats=3)
    fig = plot_importance_comparison(table, spearman)
    assert len(fig.axes) == 2
    assert "Spearman" in fig._suptitle.get_text()



def test_plot_contributions(toy_model):
    import matplotlib

    matplotlib.use("Agg")
    contributions = explain(toy_model, PATIENT)
    fig = plot_contributions(contributions, n=5, values=PATIENT)
    ax = fig.axes[0]
    assert len(ax.patches) == 5
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[-1].startswith(FEATURES[next(iter(contributions))]["label"])   # largest at the top
