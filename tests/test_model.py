"""Tests for the evaluation metrics (src/evaluate.py) and the models in src/train.py.

No data download is needed: every test uses small hand-made or random examples.
Run from the repo root:
    python -m pytest tests/test_model.py
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import recall_score

from src import evaluate as ev
from src.schema import FEATURES, FEATURE_NAMES
from src.train import (
    PLACEHOLDER_RISK_BANDS,
    build_logistic_regression,
    build_metrics_report,
    build_zero_r,
    load_split,
    run_zero_r,
    train_logistic_regression,
    train_zero_r,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# Hand-made example: 4 patients with disease, 4 without.
#               TP   TP   FN   TP   TN   FP   TN   TN
Y_TRUE = [1, 1, 1, 1, 0, 0, 0, 0]
Y_PRED = [1, 1, 0, 1, 0, 1, 0, 0]
# -> TP = 3, FN = 1, TN = 3, FP = 1


# ----------------------------------------------------- confusion-based metrics


def test_confusion_counts():
    assert ev.confusion_counts(Y_TRUE, Y_PRED) == {"tp": 3, "fp": 1, "tn": 3, "fn": 1}


def test_metrics_from_labels_match_hand_calculation():
    assert ev.sensitivity(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert ev.specificity(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert ev.ppv(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert ev.npv(Y_TRUE, Y_PRED) == pytest.approx(3 / 4)
    assert ev.accuracy(Y_TRUE, Y_PRED) == pytest.approx(6 / 8)


def test_asymmetric_example():
    y_true = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0, 0, 0]  # TP 1, FN 2, FP 2, TN 5
    assert ev.sensitivity(y_true, y_pred) == pytest.approx(1 / 3)
    assert ev.specificity(y_true, y_pred) == pytest.approx(5 / 7)
    assert ev.ppv(y_true, y_pred) == pytest.approx(1 / 3)
    assert ev.npv(y_true, y_pred) == pytest.approx(5 / 7)


def test_sensitivity_and_specificity_agree_with_sklearn():
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, 200)
    y_pred = rng.integers(0, 2, 200)
    assert ev.sensitivity(y_true, y_pred) == pytest.approx(recall_score(y_true, y_pred, pos_label=1))
    assert ev.specificity(y_true, y_pred) == pytest.approx(recall_score(y_true, y_pred, pos_label=0))


def test_undefined_metrics_are_nan():
    # The model never predicts disease -> PPV has no denominator.
    assert math.isnan(ev.ppv([1, 0, 0], [0, 0, 0]))
    # No patient with disease -> sensitivity has no denominator.
    assert math.isnan(ev.sensitivity([0, 0, 0], [0, 1, 0]))


def test_to_labels_uses_greater_or_equal():
    assert ev.to_labels([0.2, 0.5, 0.7]).tolist() == [0, 1, 1]
    assert ev.to_labels([0.2, 0.5, 0.7], threshold=0.6).tolist() == [0, 0, 1]


# ------------------------------------------------- probability-based metrics


def test_roc_auc_perfect_reversed_and_constant():
    y = [0, 0, 1, 1]
    assert ev.roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert ev.roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert ev.roc_auc(y, [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_roc_auc_is_nan_with_one_class():
    assert math.isnan(ev.roc_auc([1, 1, 1], [0.2, 0.5, 0.9]))


def test_pr_auc():
    assert ev.pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    # Constant scores: average precision equals the share of positives.
    assert ev.pr_auc([0, 0, 0, 1], [0.3, 0.3, 0.3, 0.3]) == pytest.approx(0.25)
    assert math.isnan(ev.pr_auc([0, 0, 0], [0.1, 0.2, 0.3]))


def test_brier():
    assert ev.brier([0, 1], [0.0, 1.0]) == pytest.approx(0.0)
    assert ev.brier([0, 1], [0.5, 0.5]) == pytest.approx(0.25)
    assert ev.brier([0, 1], [1.0, 0.0]) == pytest.approx(1.0)
    assert ev.brier([1, 0, 1], [0.8, 0.3, 0.6]) == pytest.approx((0.04 + 0.09 + 0.16) / 3)


# ------------------------------------------------------------- input checks


@pytest.mark.parametrize(
    "y_true, y_prob",
    [
        ([0, 1, 2], [0.1, 0.2, 0.3]),  # label that is not 0/1
        ([0, 1], [0.1, 0.2, 0.3]),  # different lengths
        ([0, 1], [0.1, 1.2]),  # probability above 1
        ([0, 1], [-0.1, 0.5]),  # probability below 0
        ([0, 1], [0.1, float("nan")]),  # missing probability
        ([], []),  # nothing to evaluate
    ],
)
def test_bad_input_raises(y_true, y_prob):
    with pytest.raises(ValueError):
        ev.evaluate(y_true, y_prob)


# ------------------------------------------------- evaluate() and metrics.json


def test_evaluate_returns_interface_keys():
    metrics = ev.evaluate(Y_TRUE, [0.9, 0.8, 0.4, 0.7, 0.1, 0.6, 0.2, 0.3])
    assert tuple(metrics) == ev.METRIC_KEYS
    assert metrics["n_test"] == 8
    assert metrics["threshold"] == 0.5
    # Same probabilities thresholded at 0.5 give Y_PRED.
    assert metrics["sensitivity"] == pytest.approx(3 / 4)
    for key in ("roc_auc", "pr_auc", "brier", "sensitivity", "specificity", "ppv", "npv", "accuracy"):
        assert 0.0 <= metrics[key] <= 1.0


def test_evaluate_accepts_pandas_input():
    y = pd.Series([0, 1, 1, 0], name="target")
    p = pd.Series([0.2, 0.7, 0.6, 0.4])
    assert ev.evaluate(y, p)["accuracy"] == pytest.approx(1.0)


def test_save_metrics_writes_valid_json_with_null(tmp_path):
    metrics = {"model": "zero_r", **ev.evaluate([1, 0, 0, 1], [0.0, 0.0, 0.0, 0.0])}
    path = ev.save_metrics(metrics, tmp_path / "models" / "metrics.json")

    text = path.read_text()
    assert "NaN" not in text
    loaded = json.loads(text)
    assert loaded["ppv"] is None  # never predicts disease
    assert loaded["model"] == "zero_r"
    assert loaded["n_test"] == 4


# ---------------------------------------------------------------- ZeroR baseline


def _toy_data(n=100, share_positive=0.3, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.integers(30, 80, n), "chol": rng.integers(150, 350, n)})
    y = pd.Series((rng.random(n) < share_positive).astype(int), name="target")
    return X, y


def test_zero_r_is_a_dummy_classifier():
    model = build_zero_r()
    assert type(model).__name__ == "DummyClassifier"
    assert model.strategy == "prior"


def test_zero_r_predicts_majority_class_with_training_prevalence():
    X, y = _toy_data()
    model = train_zero_r(X, y)

    majority = int(y.mean() >= 0.5)
    assert set(model.predict(X)) == {majority}
    risk = model.predict_proba(X)[:, 1]
    assert np.allclose(risk, y.mean())


def test_zero_r_metrics_show_why_accuracy_is_not_enough():
    X, y = _toy_data(n=200, share_positive=0.3)
    X_train, X_test, y_train, y_test = X[:150], X[150:], y[:150], y[150:]
    metrics = run_zero_r(X_train, X_test, y_train, y_test)

    assert metrics["model"] == "zero_r"
    assert metrics["sensitivity"] == 0.0  # finds no patient with disease
    assert metrics["specificity"] == 1.0
    assert metrics["roc_auc"] == pytest.approx(0.5)
    assert metrics["accuracy"] == pytest.approx(1 - y_test.mean())
    assert math.isnan(metrics["ppv"])


def test_load_split_is_stratified_and_reproducible(tmp_path):
    rng = np.random.default_rng(1)
    raw = pd.DataFrame({
        "age": rng.integers(30, 80, 100),
        "ca": ["?" if i % 10 == 0 else "0.0" for i in range(100)],
        "num": [0] * 54 + [1] * 20 + [2] * 14 + [3] * 8 + [4] * 4,
    })
    csv = tmp_path / "heart_cleveland.csv"
    raw.to_csv(csv, index=False)

    X_train, X_test, y_train, y_test = load_split(csv)
    assert len(X_test) == 25 and len(X_train) == 75
    assert "num" not in X_train.columns
    assert y_train.name == "target" and set(y_train) <= {0, 1}
    assert X_train["ca"].isna().any()  # "?" read as missing
    # Stratified: 46 of 100 have disease (num > 0); 25% of them is 11.5, so 11 or 12 go to test.
    assert y_test.sum() in (11, 12)
    assert y_train.sum() + y_test.sum() == 46
    # Seed 42: the same rows every time.
    assert load_split(csv)[1].index.equals(X_test.index)


def test_load_split_explains_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data.py"):
        load_split(tmp_path / "missing.csv")


# ------------------------------------------------------- logistic regression


def _toy_patients(n=120, seed=0):
    """Random patients with valid codes and values from schema.py, and a label linked to age and cp."""
    rng = np.random.default_rng(seed)
    data = {}
    for name, info in FEATURES.items():
        if info["type"] == "numeric":
            data[name] = rng.uniform(info["min"], info["max"], n).round(1)
        else:
            data[name] = rng.choice(list(info["options"]), n).astype(float)
    X = pd.DataFrame(data)[FEATURE_NAMES]
    logit = 0.08 * (X["age"] - 55) + 1.2 * (X["cp"] == 4)
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="target")
    return X, y


def test_logistic_regression_pipeline_steps():
    model = build_logistic_regression()
    assert list(model.named_steps) == ["preprocess", "model"]
    assert type(model.named_steps["model"]).__name__ == "LogisticRegression"


def test_logistic_regression_gives_probabilities_with_missing_values():
    X, y = _toy_patients()
    X.loc[:10, ["ca", "thal", "chol"]] = np.nan  # missing values, as in the UCI files
    model = train_logistic_regression(X, y)

    risk = model.predict_proba(X)[:, 1]
    assert risk.shape == (len(X),)
    assert ((risk >= 0) & (risk <= 1)).all()


def test_logistic_regression_handles_one_patient_and_unseen_code():
    X, y = _toy_patients()
    model = train_logistic_regression(X, y)

    patient = X.iloc[[0]].copy()
    patient["thal"] = 99.0  # code never seen in training: ignored, no error
    patient["ca"] = np.nan
    risk = model.predict_proba(patient)[:, 1]
    assert 0.0 <= risk[0] <= 1.0


def test_logistic_regression_uses_schema_column_order():
    X, y = _toy_patients()
    model = train_logistic_regression(X[FEATURE_NAMES[::-1]], y)  # columns in another order
    assert list(model.feature_names_in_) == FEATURE_NAMES


# ------------------------------------------------------------- metrics.json


def _report():
    model = ev.evaluate([1, 0, 1, 0], [0.9, 0.2, 0.6, 0.4])
    zero_r = {"model": "zero_r", **ev.evaluate([1, 0, 1, 0], [0.4, 0.4, 0.4, 0.4])}
    return build_metrics_report("logistic_regression", model, zero_r, note="test")


def test_metrics_report_structure():
    report = _report()
    assert report["model"] == "logistic_regression"
    for key in ev.METRIC_KEYS:
        assert key in report
        assert key in report["zero_r"]
    assert "model" not in report["zero_r"]
    assert report["risk_bands"] == PLACEHOLDER_RISK_BANDS
    assert report["sklearn_version"]
    assert report["note"] == "test"


def test_metrics_report_saves_as_valid_json(tmp_path):
    path = ev.save_metrics(_report(), tmp_path / "metrics.json")
    loaded = json.loads(path.read_text())
    assert loaded["zero_r"]["ppv"] is None  # ZeroR never predicts disease
    assert loaded["roc_auc"] == pytest.approx(1.0)


def test_committed_metrics_json_follows_the_interface():
    """models/metrics.json is what the app and the report read (docs/interfaces.md, section 4)."""
    metrics = json.loads((REPO_ROOT / "models" / "metrics.json").read_text())
    for key in ("model", *ev.METRIC_KEYS):
        assert key in metrics, key
    for key in ("roc_auc", "pr_auc", "brier", "sensitivity", "specificity", "ppv", "npv"):
        assert 0.0 <= metrics[key] <= 1.0, key
    assert metrics["n_test"] > 0
    bands = metrics["risk_bands"]
    assert 0.0 < bands["low_max"] < bands["high_min"] < 1.0
    # The model has to beat the baseline.
    assert metrics["roc_auc"] > metrics["zero_r"]["roc_auc"]
    assert metrics["brier"] < metrics["zero_r"]["brier"]


# -------------------------------------------------------------- cross-validation

from src.train import cross_validate, format_cv, make_folds  # noqa: E402


def test_folds_are_stratified_and_cover_every_patient():
    X, y = _toy_patients(n=100)
    seen = []
    for _, val_idx in make_folds().split(X, y):
        seen.extend(val_idx)
        assert abs(y.iloc[val_idx].mean() - y.mean()) < 0.05
    assert sorted(seen) == list(range(100))  # every patient is held out exactly once


def test_cross_validate_returns_folds_summary_and_oof_risk():
    X, y = _toy_patients(n=150)
    result = cross_validate(build_logistic_regression(), X, y)

    assert len(result["folds"]) == 5
    assert set(result["mean"]) == set(result["std"])
    assert "roc_auc" in result["mean"] and "n_test" not in result["mean"]
    assert sum(fold["n_test"] for fold in result["folds"]) == 150
    oof = result["oof_risk"]
    assert oof.shape == (150,) and not np.isnan(oof).any()
    assert ((oof >= 0) & (oof <= 1)).all()


def test_cross_validate_is_reproducible_and_does_not_change_the_estimator():
    X, y = _toy_patients(n=120)
    estimator = build_logistic_regression()
    first = cross_validate(estimator, X, y)
    second = cross_validate(estimator, X, y)
    assert np.allclose(first["oof_risk"], second["oof_risk"])
    assert not hasattr(estimator.named_steps["model"], "coef_")  # only clones were fitted


def test_cross_validate_zero_r_baseline():
    X, _ = _toy_patients(n=100)
    y = pd.Series([1] * 30 + [0] * 70, name="target")  # minority with disease, as in Cleveland
    result = cross_validate(build_zero_r(), X, y)
    assert result["mean"]["roc_auc"] == pytest.approx(0.5)
    assert math.isnan(result["mean"]["ppv"])  # never predicts disease in any fold
    assert "n/a" in format_cv("ZeroR", result)
