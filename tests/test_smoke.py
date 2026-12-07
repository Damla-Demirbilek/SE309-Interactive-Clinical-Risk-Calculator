"""Smoke tests: the shared modules import and agree on the interface (owner: Hamit).

These keep CI meaningful from day one; the real tests live in each owner's file
(test_model.py, test_validation.py, test_data_prep.py, test_explain.py, ...).
"""

import importlib

import pytest

UCI_FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]


def test_schema_has_the_13_uci_features_in_order():
    from src.schema import FEATURE_NAMES

    assert list(FEATURE_NAMES) == UCI_FEATURES


@pytest.mark.parametrize("module", ["src.schema", "app.validation"])
def test_module_imports(module):
    importlib.import_module(module)


def test_validate_returns_bool_and_list():
    from app.validation import validate

    is_valid, errors = validate({})
    assert isinstance(is_valid, bool)
    assert isinstance(errors, list)
