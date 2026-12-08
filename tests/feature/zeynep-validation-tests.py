"""Unit tests for app/validation.py (owner: Zeynep Selin)."""

import numpy as np
import pytest

from app.validation import validate
from src.schema import FEATURES


def valid_patient():
    return {
        "age": 54,
        "sex": 1,
        "cp": 4,
        "trestbps": 130,
        "chol": 250,
        "fbs": 0,
        "restecg": 0,
        "thalach": 150,
        "exang": 0,
        "oldpeak": 1.0,
        "slope": 2,
        "ca": 0,
        "thal": 3,
    }


# --- valid input ---

def test_valid_patient_has_no_errors():
    is_valid, errors = validate(valid_patient())
    assert is_valid is True
    assert errors == []


@pytest.mark.parametrize("name", [n for n, i in FEATURES.items() if i["type"] == "numeric"])
def test_numeric_limits_are_accepted(name):
    info = FEATURES[name]
    for value in (info["min"], info["max"]):
        patient = valid_patient()
        patient[name] = value
        assert validate(patient) == (True, [])


def test_negative_oldpeak_is_accepted():
    patient = valid_patient()
    patient["oldpeak"] = -2.5
    assert validate(patient) == (True, [])


def test_numpy_numbers_are_accepted():
    # values taken from a DataFrame row are numpy types, not plain int/float
    patient = {name: np.int64(value) for name, value in valid_patient().items()}
    patient["oldpeak"] = np.float64(1.5)
    assert validate(patient) == (True, [])


# --- out of range ---

@pytest.mark.parametrize("name", [n for n, i in FEATURES.items() if i["type"] == "numeric"])
def test_numeric_out_of_range_is_rejected(name):
    info = FEATURES[name]
    for value in (info["min"] - 1, info["max"] + 1):
        patient = valid_patient()
        patient[name] = value
        is_valid, errors = validate(patient)
        assert is_valid is False
        assert len(errors) == 1
        assert info["label"] in errors[0]
        assert "must be between" in errors[0]


def test_error_message_shows_range_and_unit():
    patient = valid_patient()
    patient["chol"] = 700
    _, errors = validate(patient)
    assert errors == ["Serum cholesterol must be between 100 and 600 mg/dl."]


# --- wrong type ---

@pytest.mark.parametrize("bad_value", ["abc", "54", None, True, float("nan"), [54]])
def test_non_number_is_rejected(bad_value):
    patient = valid_patient()
    patient["age"] = bad_value
    is_valid, errors = validate(patient)
    assert is_valid is False
    assert errors == ["Age must be a number."]


# --- categorical ---

@pytest.mark.parametrize("name", [n for n, i in FEATURES.items() if i["type"] == "categorical"])
def test_unknown_category_is_rejected(name):
    patient = valid_patient()
    patient[name] = 99
    is_valid, errors = validate(patient)
    assert is_valid is False
    assert errors[0].startswith(FEATURES[name]["label"] + " must be one of:")


def test_bool_is_not_a_category():
    patient = valid_patient()
    patient["sex"] = True
    is_valid, _ = validate(patient)
    assert is_valid is False


# --- several errors and unknown fields ---

def test_all_errors_are_reported_together():
    patient = valid_patient()
    patient["age"] = 150
    patient["cp"] = 9
    patient["chol"] = "high"
    is_valid, errors = validate(patient)
    assert is_valid is False
    assert len(errors) == 3


def test_unknown_field_is_reported():
    patient = valid_patient()
    patient["weight"] = 70
    is_valid, errors = validate(patient)
    assert is_valid is False
    assert errors == ["Unknown field: weight."]
