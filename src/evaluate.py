"""Clinical evaluation metrics for the heart disease risk model.

Every function takes the true labels (0 = no heart disease, 1 = heart disease)
and either predicted labels or predicted probabilities of class 1.

Threshold-based metrics (sensitivity, specificity, PPV, NPV, accuracy) turn a
probability into "disease" when it is >= the threshold. Until the threshold is
chosen on 16 Dec, 0.5 is used.

A metric that cannot be computed is returned as NaN, for example PPV when the
model never predicts "disease" (ZeroR does exactly this). save_metrics() writes
NaN as null, so models/metrics.json stays valid JSON.

The keys returned by evaluate() follow docs/interfaces.md, section 4.
"""

import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)

DEFAULT_THRESHOLD = 0.5

# Order of the keys in metrics.json (besides "model").
METRIC_KEYS = (
    "threshold",
    "roc_auc",
    "pr_auc",
    "brier",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "accuracy",
    "n_test",
)


# ---------------------------------------------------------------- input checks


def _labels(y_true):
    """Return y_true as a 1-D int array of 0/1, or raise ValueError."""
    y = np.asarray(y_true).ravel()
    if y.size == 0:
        raise ValueError("y_true is empty.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")
    return y.astype(int)


def _probabilities(y_prob, n):
    """Return y_prob as a 1-D float array in [0, 1] of length n, or raise ValueError."""
    p = np.asarray(y_prob, dtype=float).ravel()
    if p.size != n:
        raise ValueError(f"Got {p.size} probabilities for {n} labels.")
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("Probabilities must be between 0 and 1.")
    return p


def _safe_ratio(numerator, denominator):
    return numerator / denominator if denominator else math.nan


def to_labels(y_prob, threshold=DEFAULT_THRESHOLD):
    """Turn probabilities into 0/1 predictions: 1 when probability >= threshold."""
    p = np.asarray(y_prob, dtype=float).ravel()
    return (p >= threshold).astype(int)


# ---------------------------------------------------- metrics from 0/1 labels


def confusion_counts(y_true, y_pred):
    """Return {"tp", "fp", "tn", "fn"} with class 1 (heart disease) as positive."""
    y = _labels(y_true)
    pred = _labels(y_pred)
    if pred.size != y.size:
        raise ValueError(f"Got {pred.size} predictions for {y.size} labels.")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def sensitivity(y_true, y_pred):
    """Share of patients with heart disease that the model finds: TP / (TP + FN)."""
    c = confusion_counts(y_true, y_pred)
    return _safe_ratio(c["tp"], c["tp"] + c["fn"])


def specificity(y_true, y_pred):
    """Share of patients without heart disease that the model clears: TN / (TN + FP)."""
    c = confusion_counts(y_true, y_pred)
    return _safe_ratio(c["tn"], c["tn"] + c["fp"])


def ppv(y_true, y_pred):
    """Positive predictive value: of those flagged as disease, share who have it. TP / (TP + FP)."""
    c = confusion_counts(y_true, y_pred)
    return _safe_ratio(c["tp"], c["tp"] + c["fp"])


def npv(y_true, y_pred):
    """Negative predictive value: of those cleared, share who are healthy. TN / (TN + FN)."""
    c = confusion_counts(y_true, y_pred)
    return _safe_ratio(c["tn"], c["tn"] + c["fn"])


def accuracy(y_true, y_pred):
    """Share of correct predictions. Reported only to compare with ZeroR."""
    c = confusion_counts(y_true, y_pred)
    return _safe_ratio(c["tp"] + c["tn"], sum(c.values()))


# --------------------------------------------- metrics from probabilities


def roc_auc(y_true, y_prob):
    """Area under the ROC curve. NaN if y_true has only one class."""
    y = _labels(y_true)
    p = _probabilities(y_prob, y.size)
    if np.unique(y).size < 2:
        return math.nan
    return float(roc_auc_score(y, p))


def pr_auc(y_true, y_prob):
    """Area under the precision-recall curve, as average precision. NaN if there are no positives."""
    y = _labels(y_true)
    p = _probabilities(y_prob, y.size)
    if y.sum() == 0:
        return math.nan
    return float(average_precision_score(y, p))


def brier(y_true, y_prob):
    """Brier score: mean squared difference between probability and outcome. 0 is perfect."""
    y = _labels(y_true)
    p = _probabilities(y_prob, y.size)
    return float(brier_score_loss(y, p))


# ------------------------------------------------------------------ summary


def evaluate(y_true, y_prob, threshold=DEFAULT_THRESHOLD):
    """Compute every metric for one model on one data set.

    Returns a dict with the keys in METRIC_KEYS, ready for metrics.json.
    """
    y = _labels(y_true)
    p = _probabilities(y_prob, y.size)
    pred = to_labels(p, threshold)
    return {
        "threshold": float(threshold),
        "roc_auc": roc_auc(y, p),
        "pr_auc": pr_auc(y, p),
        "brier": brier(y, p),
        "sensitivity": sensitivity(y, pred),
        "specificity": specificity(y, pred),
        "ppv": ppv(y, pred),
        "npv": npv(y, pred),
        "accuracy": accuracy(y, pred),
        "n_test": int(y.size),
    }


def _json_ready(value):
    """Turn NaN into None and NumPy numbers into plain Python numbers, recursively."""
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def save_metrics(metrics, path):
    """Write metrics to a JSON file. NaN becomes null."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(_json_ready(metrics), f, indent=2, allow_nan=False)
        f.write("\n")
    return path
