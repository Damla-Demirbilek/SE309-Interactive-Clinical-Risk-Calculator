"""Unit tests for app/risk.py (owner: Zeynep Selin)."""

import math

import pytest

from app.risk import (
    BAND_NAMES,
    load_metrics,
    load_model,
    predict_risk,
    reasons_in_words,
    risk_band,
    to_model_input,
    top_reasons,
)
from src.schema import FEATURE_NAMES

BANDS = {"low_max": 0.25, "high_min": 0.75}


def patient(**changes):
    values = {
        "age": 54, "sex": 1, "cp": 4, "trestbps": 130, "chol": 250,
        "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0,
        "oldpeak": 1.0, "slope": 2, "ca": 0, "thal": 3,
    }
    values.update(changes)
    return values


@pytest.fixture(scope="module")
def model():
    return load_model()


# ------------------------------------------------------------ risk_band


@pytest.mark.parametrize("risk, expected", [
    (0.0, "low"),
    (0.10, "low"),
    (0.2499, "low"),
    (0.25, "medium"),   # cut-off itself belongs to the higher band
    (0.50, "medium"),
    (0.7499, "medium"),
    (0.75, "high"),
    (1.0, "high"),
])
def test_risk_band(risk, expected):
    assert risk_band(risk, BANDS) == expected


@pytest.mark.parametrize("risk", [-0.1, 1.1, math.nan, None])
def test_risk_band_rejects_impossible_risk(risk):
    with pytest.raises(ValueError):
        risk_band(risk, BANDS)


def test_risk_band_uses_the_given_cut_offs():
    assert risk_band(0.3, {"low_max": 0.2, "high_min": 0.5}) == "medium"
    assert risk_band(0.3, {"low_max": 0.4, "high_min": 0.8}) == "low"


# ------------------------------------------------------- to_model_input


def test_model_input_has_one_row_in_model_column_order():
    frame = to_model_input(patient())
    assert frame.shape == (1, len(FEATURE_NAMES))
    assert list(frame.columns) == FEATURE_NAMES


def test_empty_field_becomes_nan():
    frame = to_model_input(patient(ca=None))
    assert math.isnan(frame.loc[0, "ca"])


# ------------------------------------------------- saved model and metrics


def test_metrics_have_threshold_and_bands():
    metrics = load_metrics()
    bands = metrics["risk_bands"]
    assert 0 < bands["low_max"] < bands["high_min"] < 1
    assert 0 < metrics["threshold"] < 1


def test_predict_risk_is_a_probability(model):
    risk = predict_risk(model, patient())
    assert 0 <= risk <= 1
    assert risk_band(risk, load_metrics()["risk_bands"]) in BAND_NAMES


def test_predict_risk_works_with_an_empty_field(model):
    risk = predict_risk(model, patient(ca=None, thal=None))
    assert 0 <= risk <= 1


def test_high_risk_patient_scores_higher_than_low_risk_patient(model):
    low = patient(age=40, sex=0, cp=3, thalach=175, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3)
    high = patient(age=65, sex=1, cp=4, thalach=110, exang=1, oldpeak=3.0, slope=2, ca=2, thal=7)
    assert predict_risk(model, high) > predict_risk(model, low)


# ------------------------------------------------------------ explanation


def test_top_reasons_gives_five_variables_largest_first(model):
    reasons = top_reasons(model, patient())
    assert len(reasons) == 5
    assert set(reasons) <= set(FEATURE_NAMES)
    sizes = [abs(value) for value in reasons.values()]
    assert sizes == sorted(sizes, reverse=True)


def test_reasons_in_words_splits_by_sign():
    raises, lowers = reasons_in_words({"cp": 1.2, "thalach": -0.7, "ca": 0.4})
    assert raises == ["Chest pain type", "Major vessels coloured by fluoroscopy"]
    assert lowers == ["Maximum heart rate during exercise"]
