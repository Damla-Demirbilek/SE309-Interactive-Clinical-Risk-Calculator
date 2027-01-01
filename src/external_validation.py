"""External validation: test the saved Cleveland models on the three other centres.

The models are never retrained here. Each centre (Hungary, Switzerland, VA
Long Beach) is cleaned with the same rules as Cleveland (data_prep.load_external)
and scored with the saved full and reduced models. Results go to
models/external_metrics.json with the same metric keys as models/metrics.json.

Every centre gets the metrics of metrics.json (at the same threshold as
Cleveland, read from metrics.json) plus calibration-in-the-large: the mean
predicted risk next to the observed disease rate, because the disease rate
differs a lot between centres (36% to 93%).

Run from the repo root, after `python data/download_data.py`:
    python -m src.external_validation           # compute and save external_metrics.json
    python -m src.external_validation --draft   # placeholder file with the agreed keys
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from src.data_prep import EXTERNAL_CSV, load_external
from sklearn.linear_model import LogisticRegression

from src.evaluate import (
    DEFAULT_THRESHOLD,
    METRIC_KEYS,
    brier,
    evaluate,
    roc_auc,
    save_metrics,
    sensitivity,
    specificity,
    to_labels,
)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATHS = {
    "full": MODELS_DIR / "risk_model.joblib",
    "reduced": MODELS_DIR / "risk_model_reduced.joblib",  # without ca, thal, slope
}
OUTPUT_PATH = MODELS_DIR / "external_metrics.json"
CLEVELAND_METRICS_PATH = MODELS_DIR / "metrics.json"
CENTRES = list(EXTERNAL_CSV)  # "hungary", "switzerland", "va"

# 1000 resamples for the 95% intervals; fixed seed so the intervals are the same every run
N_BOOTSTRAP = 1000
SEED = 42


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


def cleveland_threshold(path=CLEVELAND_METRICS_PATH):
    """The threshold used for Cleveland, so every centre is judged the same way."""
    if not Path(path).exists():
        return DEFAULT_THRESHOLD
    return float(json.loads(Path(path).read_text()).get("threshold", DEFAULT_THRESHOLD))


def calibration_in_the_large(y, risk):
    """Mean predicted risk next to the observed disease rate (both 0–1)."""
    return {"mean_predicted_risk": float(np.mean(risk)), "observed_rate": float(np.mean(y))}


def calibration_slope(y, risk):
    """Intercept and slope of a logistic fit of the outcome on the model's log-odds.

    Slope 1 and intercept 0 = perfectly calibrated. Slope below 1 means the
    risks are too extreme; the intercept shows a shift up or down.
    """
    # keep risks away from exactly 0 and 1, where the log-odds would be infinite
    p = np.clip(np.asarray(risk, dtype=float), 1e-6, 1 - 1e-6)
    log_odds = np.log(p / (1 - p)).reshape(-1, 1)
    y = np.asarray(y)
    # a fit needs patients with and without disease
    if len(np.unique(y)) < 2:
        return {"calibration_intercept": None, "calibration_slope": None}
    fit = LogisticRegression(C=1e10, max_iter=1000).fit(log_odds, y)  # C=1e10: no penalty
    return {"calibration_intercept": float(fit.intercept_[0]), "calibration_slope": float(fit.coef_[0][0])}


def bootstrap_ci(y, risk, threshold, n_boot=N_BOOTSTRAP, seed=SEED):
    """95% bootstrap intervals for ROC-AUC, Brier, sensitivity and specificity.

    Patients are drawn with replacement; a draw without both classes gives NaN
    for the metrics that need both and is left out of that metric's interval.
    """
    y = np.asarray(y)
    risk = np.asarray(risk, dtype=float)
    rng = np.random.default_rng(seed)
    draws = {"roc_auc": [], "brier": [], "sensitivity": [], "specificity": []}
    for _ in range(n_boot):
        # draw as many patients as the centre has, with replacement
        idx = rng.integers(0, len(y), len(y))
        y_b, p_b = y[idx], risk[idx]
        labels = to_labels(p_b, threshold)
        draws["roc_auc"].append(roc_auc(y_b, p_b))
        draws["brier"].append(brier(y_b, p_b))
        draws["sensitivity"].append(sensitivity(y_b, labels))
        draws["specificity"].append(specificity(y_b, labels))
    # the middle 95% of the resampled values is the interval (NaN draws are skipped)
    return {
        name: [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))]
        for name, values in draws.items()
    }


def evaluate_centre(model, centre, threshold, n_boot=N_BOOTSTRAP):
    """All metrics of one model in one centre."""
    X, y = load_external(centre)
    risk = predict_risk(model, X)  # the saved model is only used, never refitted
    # same metrics and threshold as Cleveland, so the centres can be compared
    result = evaluate(y, risk, threshold)
    result["n_disease"] = int(y.sum())
    result["n_no_disease"] = int(len(y) - y.sum())
    # calibration: are the risks right on average, and are they too extreme or too cautious?
    result.update(calibration_in_the_large(y, risk))
    result.update(calibration_slope(y, risk))
    result["ci_95"] = bootstrap_ci(y, risk, threshold, n_boot=n_boot)
    return result


def run(threshold=None):
    """Score every saved model in every centre; a model that is not saved yet gets nulls."""
    threshold = cleveland_threshold() if threshold is None else threshold
    results = {}
    for name in MODEL_PATHS:
        model = load_model(name)
        # a model that is not saved yet keeps the agreed keys with null values
        if model is None:
            results[name] = draft_metrics()[name]
            continue
        results[name] = {centre: evaluate_centre(model, centre, threshold) for centre in CENTRES}
    results["note"] = (
        f"Threshold {threshold} from metrics.json. Models trained on Cleveland only, "
        f"never on these centres. ci_95: {N_BOOTSTRAP} bootstrap draws, seed {SEED}. "
        "A model shown with nulls was not saved yet."
    )
    return results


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

    results = run()
    save_metrics(results, OUTPUT_PATH)
    print(json.dumps(json.loads(OUTPUT_PATH.read_text()), indent=2))


if __name__ == "__main__":
    main()
