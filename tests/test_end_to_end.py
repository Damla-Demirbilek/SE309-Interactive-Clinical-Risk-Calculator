"""End-to-end test: form values -> input validation -> saved model -> risk, band and explanation.

The same path the Streamlit app follows when the user presses "Calculate risk".
Uses the saved model in models/ and made-up patients (the scenario cards of the
usability test), so no data download is needed.
"""

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

from app.validation import validate
from src.explain import explain, log_odds_parts, top_contributions
from src.schema import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "risk_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

# Scenario cards A (low risk), B (high risk), C (in between): docs/usability/scenarios.md
CARD_A = {"age": 42, "sex": 0, "cp": 3, "trestbps": 118, "chol": 195, "fbs": 0, "restecg": 0,
          "thalach": 172, "exang": 0, "oldpeak": 0.0, "slope": 1, "ca": 0, "thal": 3}
CARD_B = {"age": 63, "sex": 1, "cp": 4, "trestbps": 150, "chol": 268, "fbs": 1, "restecg": 2,
          "thalach": 118, "exang": 1, "oldpeak": 2.6, "slope": 2, "ca": 2, "thal": 7}
CARD_C = {"age": 56, "sex": 1, "cp": 2, "trestbps": 135, "chol": 240, "fbs": 0, "restecg": 0,
          "thalach": 148, "exang": 0, "oldpeak": 1.0, "slope": 2, "ca": 0, "thal": 3}


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def bands():
    return json.loads(METRICS_PATH.read_text())["risk_bands"]


def band(risk, bands):
    """Low / medium / high with the cut-offs in metrics.json."""
    if risk < bands["low_max"]:
        return "low"
    return "high" if risk >= bands["high_min"] else "medium"


def run(patient, model, bands):
    """What the app does after "Calculate risk"; None when the input is rejected."""
    is_valid, errors = validate(patient)
    if not is_valid:
        return None, errors
    frame = pd.DataFrame([patient])[FEATURE_NAMES]
    risk = float(model.predict_proba(frame)[0, 1])
    return {
        "risk": risk,
        "band": band(risk, bands),
        "explanation": top_contributions(explain(model, frame)),
    }, errors


@pytest.mark.parametrize("card", [CARD_A, CARD_B, CARD_C], ids=["A", "B", "C"])
def test_valid_patient_gets_risk_band_and_explanation(card, model, bands):
    result, errors = run(card, model, bands)
    assert errors == []
    assert 0.0 <= result["risk"] <= 1.0
    assert result["band"] in {"low", "medium", "high"}
    explanation = result["explanation"]
    assert len(explanation) == 5
    assert set(explanation) <= set(FEATURE_NAMES)
    sizes = [abs(value) for value in explanation.values()]
    assert sizes == sorted(sizes, reverse=True)


def test_scenarios_are_ordered_low_to_high(model, bands):
    risks = {name: run(card, model, bands)[0]["risk"] for name, card in
             {"A": CARD_A, "B": CARD_B, "C": CARD_C}.items()}
    assert risks["A"] < risks["C"] < risks["B"]
    assert run(CARD_A, model, bands)[0]["band"] == "low"
    assert run(CARD_B, model, bands)[0]["band"] == "high"


def test_explanation_matches_the_risk(model):
    """The explanation the user sees comes from the same numbers as the risk."""
    intercept, contributions = log_odds_parts(model, CARD_C)
    risk = model.predict_proba(pd.DataFrame([CARD_C])[FEATURE_NAMES])[0, 1]
    if not hasattr(model.named_steps["model"], "calibrated_classifiers_"):
        assert 1 / (1 + math.exp(-(intercept + sum(contributions.values())))) == pytest.approx(risk, abs=1e-9)


def test_exercise_angina_raises_the_risk(model, bands):
    """Usability task T5: changing one answer moves the risk in the expected direction."""
    before = run(CARD_C, model, bands)[0]["risk"]
    after = run(dict(CARD_C, exang=1), model, bands)[0]["risk"]
    assert after > before


@pytest.mark.parametrize(
    "change, word",
    [
        ({"chol": 2400}, "Cholesterol"),       # usability task T4: typing error
        ({"age": None}, "Age"),                # empty field
        ({"cp": 9}, "Chest pain"),             # option that does not exist
    ],
)
def test_invalid_input_is_stopped_before_the_model(change, word, model, bands):
    result, errors = run(dict(CARD_C, **change), model, bands)
    assert result is None
    assert errors and any(word.lower() in error.lower() for error in errors)


def test_risk_bands_in_metrics_json_are_ordered(bands):
    assert 0 < bands["low_max"] <= bands["high_min"] < 1
