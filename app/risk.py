"""Risk calculation for the app: load the saved model and turn its output into a risk band.

Kept apart from app.py (no Streamlit here), so it can be tested on its own.
The model file and metrics.json come from src/train.py (docs/interfaces.md, sections 3 and 4).
"""

import json
import math
from pathlib import Path

import joblib
import pandas as pd

from src.explain import explain, top_contributions
from src.schema import FEATURE_NAMES, FEATURES

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "models" / "risk_model.joblib"
METRICS_PATH = REPO_ROOT / "models" / "metrics.json"

BAND_NAMES = ("low", "medium", "high")


def load_model(path=MODEL_PATH):
    """Load the fitted scikit-learn Pipeline (imputation + encoding + logistic regression)."""
    return joblib.load(path)


def load_metrics(path=METRICS_PATH):
    """Read metrics.json: test metrics, threshold and risk band cut-offs."""
    with open(path) as f:
        return json.load(f)


def to_model_input(patient):
    """Turn the form values (a dict) into a one-row DataFrame in the model's column order.

    An empty field (None) becomes NaN; the pipeline fills it in the same way as in training.
    """
    row = {name: patient.get(name) for name in FEATURE_NAMES}
    frame = pd.DataFrame([row], columns=FEATURE_NAMES)
    return frame.astype(float)


def predict_risk(model, patient):
    """Return the risk of heart disease for one patient, a number between 0 and 1."""
    return float(model.predict_proba(to_model_input(patient))[0, 1])


def risk_band(risk, bands):
    """Return "low", "medium" or "high".

    bands comes from metrics.json, e.g. {"low_max": 0.25, "high_min": 0.75}:
    low = risk below low_max, high = risk at or above high_min, medium = in between.
    """
    if risk is None or math.isnan(risk) or not 0 <= risk <= 1:
        raise ValueError("Risk must be a number between 0 and 1.")
    if risk < bands["low_max"]:
        return "low"
    if risk >= bands["high_min"]:
        return "high"
    return "medium"


def top_reasons(model, patient, n=5):
    """The n variables that move this patient's risk the most, largest first.

    Returns {feature: contribution in log-odds}: positive raises the risk,
    negative lowers it (src/explain.py, docs/interfaces.md section 6).
    """
    return top_contributions(explain(model, to_model_input(patient)), n)


def reasons_in_words(contributions):
    """Split the contributions into two lists of labels: (raises the risk, lowers the risk)."""
    raises = [FEATURES[name]["label"] for name, value in contributions.items() if value > 0]
    lowers = [FEATURES[name]["label"] for name, value in contributions.items() if value < 0]
    return raises, lowers
