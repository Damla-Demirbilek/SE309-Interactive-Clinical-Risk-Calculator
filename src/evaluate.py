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


# -------------------------------------------------------------- calibration


def calibration_summary(y_true, y_prob):
    """How well the predicted risks match the observed share with disease.

    - mean_risk / observed_rate: calibration-in-the-large (should be close)
    - slope / intercept: logistic regression of the outcome on the logit of the
      predicted risk. Perfect calibration: slope 1, intercept 0. A slope below 1
      means the risks are too extreme, above 1 too cautious.
    """
    from sklearn.linear_model import LogisticRegression

    y = _labels(y_true)
    p = np.clip(_probabilities(y_prob, y.size), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    summary = {"mean_risk": float(p.mean()), "observed_rate": float(y.mean()),
               "slope": math.nan, "intercept": math.nan}
    if np.unique(y).size == 2:
        fit = LogisticRegression(penalty=None).fit(logit, y)
        summary["slope"] = float(fit.coef_[0, 0])
        summary["intercept"] = float(fit.intercept_[0])
    return summary


def calibration_table(y_true, y_prob, n_bins=5):
    """Mean predicted risk and observed share with disease in n_bins groups of equal size."""
    y = _labels(y_true)
    p = _probabilities(y_prob, y.size)
    order = np.argsort(p, kind="stable")
    rows = []
    for idx in np.array_split(order, n_bins):
        rows.append({"n": int(idx.size), "mean_risk": float(p[idx].mean()),
                     "observed_rate": float(y[idx].mean())})
    return rows


def plot_calibration(curves, n_bins=5, ax=None):
    """Calibration curve: one line per {label: (y_true, y_prob)}, diagonal = perfect."""
    import matplotlib.pyplot as plt

    from src.plot_style import COLORS, CYCLE

    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["reference"], linewidth=1, label="Perfect calibration")
    for (label, (y, p)), colour in zip(curves.items(), CYCLE):
        table = calibration_table(y, p, n_bins)
        ax.plot([row["mean_risk"] for row in table], [row["observed_rate"] for row in table],
                marker="o", color=colour, label=label)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Predicted risk")
    ax.set_ylabel("Observed share with heart disease")
    ax.legend(loc="upper left")
    return ax


def risk_band_table(y_true, y_prob, bands):
    """Patients, mean predicted risk and observed share with disease in each risk band.

    bands: {"low_max": a, "high_min": b}; low = risk < a, medium = a <= risk < b,
    high = risk >= b (the same rule the app uses).
    """
    y = _labels(y_true)
    p = _probabilities(y_prob, y.size)
    groups = {
        "low": p < bands["low_max"],
        "medium": (p >= bands["low_max"]) & (p < bands["high_min"]),
        "high": p >= bands["high_min"],
    }
    return {
        band: {"n": int(mask.sum()),
               "mean_risk": float(p[mask].mean()) if mask.any() else math.nan,
               "observed_rate": float(y[mask].mean()) if mask.any() else math.nan}
        for band, mask in groups.items()
    }


# ------------------------------------------------------------ bootstrap CIs

SUBGROUP_KEYS = ("roc_auc", "brier", "sensitivity", "specificity", "mean_risk", "observed_rate")


def _subgroup_values(y, p, threshold):
    metrics = evaluate(y, p, threshold)
    return {
        "roc_auc": metrics["roc_auc"],
        "brier": metrics["brier"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "mean_risk": float(np.mean(p)),
        "observed_rate": float(np.mean(y)),
    }


def bootstrap_metrics(y_true, y_prob, threshold=DEFAULT_THRESHOLD, n_boot=2000, seed=42, level=0.95):
    """Metrics of one group with percentile bootstrap confidence intervals.

    Patients are drawn with replacement n_boot times. A draw where a metric
    cannot be computed (e.g. ROC-AUC with only one class) is skipped for that
    metric. Returns {metric: {"value", "low", "high"}} for SUBGROUP_KEYS.
    """
    y = _labels(y_true)
    p = _probabilities(y_prob, y.size)
    point = _subgroup_values(y, p, threshold)
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in SUBGROUP_KEYS}
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, y.size)
        for key, value in _subgroup_values(y[idx], p[idx], threshold).items():
            draws[key].append(value)
    alpha = (1 - level) / 2
    result = {}
    for key in SUBGROUP_KEYS:
        values = np.array(draws[key], dtype=float)
        values = values[~np.isnan(values)]
        low, high = (np.quantile(values, [alpha, 1 - alpha]) if values.size else (math.nan, math.nan))
        result[key] = {"value": point[key], "low": float(low), "high": float(high)}
    return result


# ------------------------------------------------------------ report figures


def plot_roc(curves, threshold=None, ax=None):
    """ROC curves: one line per {label: (y_true, y_prob, colour)}, diagonal = guessing.

    With a threshold, a dot marks the sensitivity / specificity at that point.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    from src.plot_style import COLORS

    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 4.8))
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["baseline"], linewidth=1, label="ZeroR / guessing (0.50)")
    for label, (y, p, colour) in curves.items():
        fpr, tpr, _ = roc_curve(_labels(y), p)
        ax.plot(fpr, tpr, color=colour, label=f"{label} ({roc_auc(y, p):.2f})")
        if threshold is not None:
            pred = to_labels(p, threshold)
            ax.plot(1 - specificity(y, pred), sensitivity(y, pred), marker="o", color=colour)
    ax.set_xlim(-0.01, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("1 - specificity (false alarms)")
    ax.set_ylabel("Sensitivity (patients found)")
    ax.legend(loc="lower right")
    return ax


def plot_subgroups(results, metrics=("roc_auc", "sensitivity", "specificity"), names=None):
    """One panel per metric: value and 95% CI of every group (output of train.subgroup_metrics)."""
    import matplotlib.pyplot as plt

    from src.plot_style import COLORS

    names = names or {}
    titles = {"roc_auc": "ROC-AUC", "sensitivity": "Sensitivity", "specificity": "Specificity", "brier": "Brier score"}
    groups = list(results)[::-1]  # first group at the top
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics) + 1, 0.45 * len(groups) + 1.4), sharey=True)
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        for row, group in enumerate(groups):
            r = results[group][metric]
            ax.plot([r["low"], r["high"]], [row, row], color=COLORS["model"])
            ax.plot(r["value"], row, marker="o", color=COLORS["model"])
        ax.axvline(results["all"][metric]["value"], color=COLORS["reference"], linestyle="--", linewidth=1)
        ax.set_xlim(0, 1)
        ax.set_title(titles.get(metric, metric))
    np.atleast_1d(axes)[0].set_yticks(
        range(len(groups)), [f"{names.get(g, g)} (n={results[g]['n']}, {results[g]['n_disease']} ill)" for g in groups])
    fig.supxlabel("Dot: value · line: 95% interval · dashed: all patients", fontsize=9)
    fig.tight_layout()
    return fig
