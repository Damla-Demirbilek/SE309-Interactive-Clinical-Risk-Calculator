"""External validation: test the saved Cleveland models on the three other centres.

The models are never retrained here. Each centre (Hungary, Switzerland, VA
Long Beach) is cleaned with the same rules as Cleveland (data_prep.load_external)
and scored with the saved full and reduced models. Results go to
models/external_metrics.json with the same metric keys as models/metrics.json.

Run from the repo root, after `python data/download_data.py`:
    python -m src.external_validation --draft   # placeholder file with the agreed keys
"""

import argparse
from pathlib import Path

import joblib

from src.data_prep import EXTERNAL_CSV, load_external
from src.evaluate import METRIC_KEYS, save_metrics

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATHS = {
    "full": MODELS_DIR / "risk_model.joblib",
    "reduced": MODELS_DIR / "risk_model_reduced.joblib",  # without ca, thal, slope
}
OUTPUT_PATH = MODELS_DIR / "external_metrics.json"
CENTRES = list(EXTERNAL_CSV)  # "hungary", "switzerland", "va"


def load_model(name):
    """Load a saved model ("full" or "reduced"); None if it has not been saved yet."""
    path = MODEL_PATHS[name]
    return joblib.load(path) if path.exists() else None


def predict_risk(model, X):
    """Risk of heart disease (0–1) for every patient, as the app shows it."""
    return model.predict_proba(X)[:, 1]


def centre_summary(centre):
    """Number of patients and disease rate of one centre (no model needed)."""
    _, y = load_external(centre)
    return {"n_patients": int(len(y)), "disease_rate": float(y.mean())}


def draft_metrics():
    """Placeholder with the final structure; every metric is null until Dec 17."""
    empty = {key: None for key in METRIC_KEYS}
    return {
        "full": {centre: dict(empty) for centre in CENTRES},
        "reduced": {centre: dict(empty) for centre in CENTRES},
        "note": "Draft (Dec 15): agreed keys, values are null. Real values on Dec 17.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--draft", action="store_true", help="write the placeholder file")
    args = parser.parse_args()

    if args.draft:
        save_metrics(draft_metrics(), OUTPUT_PATH)
        print(f"saved draft {OUTPUT_PATH.relative_to(MODELS_DIR.parent)}")
        return

    for centre in CENTRES:
        print(centre, centre_summary(centre))
    for name in MODEL_PATHS:
        print(f"{name} model:", "found" if load_model(name) is not None else "not saved yet")


if __name__ == "__main__":
    main()
