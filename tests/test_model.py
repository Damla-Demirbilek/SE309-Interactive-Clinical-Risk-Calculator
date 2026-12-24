"""Tests for the evaluation metrics (src/evaluate.py) and the models in src/train.py.

Most tests use small hand-made or random examples. The last group checks the
saved files in models/; one of them needs the data and is skipped without it.
Run from the repo root:
    python -m pytest tests/test_model.py
"""

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.metrics import recall_score

from src import evaluate as ev
from src.data_prep import CLEVELAND_CSV, load_clean
from src.schema import FEATURES, FEATURE_NAMES
from src.train import (
    LOGISTIC_C,
    MODEL_GRIDS,
    MODEL_PATH,
    RISK_BANDS,
    build_gradient_boosting,
    build_logistic_regression,
    build_metrics_report,
    build_random_forest,
    build_zero_r,
    compare_models,
    cross_validate,
    format_comparison,
    format_cv,
    make_folds,
    run_zero_r,
    train_logistic_regression,
    train_zero_r,
    tune,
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
    assert report["risk_bands"] == RISK_BANDS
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


# ------------------------------------------------------------ model comparison

# One or two settings per model, so the tests stay fast.
SMALL_GRIDS = {
    "logistic_regression": (build_logistic_regression, {"model__C": [0.0001, 1.0]}),
    "random_forest": (build_random_forest, {"model__n_estimators": [10]}),
}


@pytest.mark.parametrize("build", [build_random_forest, build_gradient_boosting])
def test_tree_models_give_probabilities_with_missing_values(build):
    X, y = _toy_patients()
    X.loc[:10, ["ca", "thal", "chol"]] = np.nan
    risk = build().fit(X, y).predict_proba(X)[:, 1]
    assert ((risk >= 0) & (risk <= 1)).all()


def test_tune_picks_the_setting_with_the_best_cv_brier():
    X, y = _toy_patients(n=150)
    estimator, settings = tune("logistic_regression", X, y, SMALL_GRIDS)

    scores = {
        c: cross_validate(build_logistic_regression().set_params(model__C=c), X, y)["mean"]["brier"]
        for c in (0.0001, 1.0)
    }
    assert settings == {"model__C": min(scores, key=scores.get)}
    assert not hasattr(estimator.named_steps["model"], "coef_")  # returned unfitted


def test_compare_models_scores_every_model_and_the_baseline():
    X, y = _toy_patients(n=150)
    results = compare_models(X, y, SMALL_GRIDS)

    assert list(results) == ["zero_r", "logistic_regression", "random_forest"]
    assert results["zero_r"]["mean"]["roc_auc"] == pytest.approx(0.5)
    assert results["random_forest"]["settings"] == {"n_estimators": 10}
    assert "random_forest" in format_comparison(results)


# ------------------------------------------------------- saved files in models/

same_sklearn = pytest.mark.skipif(
    sklearn.__version__ != json.loads((REPO_ROOT / "models" / "metrics.json").read_text())["sklearn_version"],
    reason="risk_model.joblib only loads with the scikit-learn version in requirements.txt",
)


@same_sklearn
def test_saved_model_predicts_between_0_and_1():
    model = joblib.load(MODEL_PATH)
    X, _ = _toy_patients(n=200)
    X.loc[:20, ["ca", "thal", "slope", "chol"]] = np.nan
    risk = model.predict_proba(X)[:, 1]
    assert ((risk >= 0) & (risk <= 1)).all()
    assert risk.std() > 0  # not the same answer for everyone
    assert list(model.feature_names_in_) == FEATURE_NAMES


@same_sklearn
@pytest.mark.skipif(not CLEVELAND_CSV.exists(), reason="run python data/download_data.py first")
def test_saved_model_gives_the_numbers_in_metrics_json():
    """The model file and metrics.json must come from the same run."""
    saved = json.loads((REPO_ROOT / "models" / "metrics.json").read_text())
    _, X_test, _, y_test = load_clean()
    metrics = ev.evaluate(y_test, joblib.load(MODEL_PATH).predict_proba(X_test)[:, 1], saved["threshold"])
    for key in ev.METRIC_KEYS:
        assert metrics[key] == pytest.approx(saved[key]), key


def test_risk_model_uses_the_setting_chosen_in_the_comparison():
    results = json.loads((REPO_ROOT / "models" / "model_comparison.json").read_text())
    assert set(results) == {"zero_r", *MODEL_GRIDS}
    assert results["logistic_regression"]["settings"]["C"] == LOGISTIC_C
    assert build_logistic_regression().named_steps["model"].C == LOGISTIC_C
    for name in MODEL_GRIDS:  # every real model beats ZeroR
        assert results[name]["mean"]["brier"] < results["zero_r"]["mean"]["brier"]


# ------------------------------------------------------------- reduced model

from src.train import (  # noqa: E402
    LOGISTIC_C_REDUCED,
    REDUCED_DROP,
    REDUCED_FEATURES,
    REDUCED_MODEL_PATH,
    build_reduced_logistic_regression,
    train_reduced_logistic_regression,
)


def test_reduced_features_leave_out_ca_thal_slope():
    assert set(REDUCED_DROP) == {"ca", "thal", "slope"}
    assert REDUCED_FEATURES == [name for name in FEATURE_NAMES if name not in REDUCED_DROP]


def test_reduced_model_ignores_the_dropped_columns():
    X, y = _toy_patients()
    model = train_reduced_logistic_regression(X, y)
    changed = X.copy()
    changed["ca"], changed["thal"], changed["slope"] = 3.0, 7.0, np.nan
    assert np.array_equal(model.predict_proba(X), model.predict_proba(changed))
    assert list(model.feature_names_in_) == FEATURE_NAMES  # same input as the risk model


def test_reduced_model_has_the_same_steps_and_setting():
    model = build_reduced_logistic_regression()
    assert list(model.named_steps) == ["preprocess", "model"]
    assert model.named_steps["model"].C == LOGISTIC_C_REDUCED


@same_sklearn
def test_saved_reduced_model_predicts_between_0_and_1():
    model = joblib.load(REDUCED_MODEL_PATH)
    X, _ = _toy_patients(n=200)
    X[["ca", "thal", "slope"]] = np.nan  # as in most external patients
    risk = model.predict_proba(X)[:, 1]
    assert ((risk >= 0) & (risk <= 1)).all() and risk.std() > 0


@same_sklearn
@pytest.mark.skipif(not CLEVELAND_CSV.exists(), reason="run python data/download_data.py first")
def test_saved_reduced_model_gives_the_numbers_in_metrics_json():
    saved = json.loads((REPO_ROOT / "models" / "metrics.json").read_text())["reduced"]
    _, X_test, _, y_test = load_clean()
    metrics = ev.evaluate(y_test, joblib.load(REDUCED_MODEL_PATH).predict_proba(X_test)[:, 1], saved["threshold"])
    for key in ev.METRIC_KEYS:
        assert metrics[key] == pytest.approx(saved[key]), key


def test_reduced_model_uses_the_setting_chosen_in_the_comparison():
    results = json.loads((REPO_ROOT / "models" / "model_comparison.json").read_text())
    assert results["logistic_regression_reduced"]["settings"]["C"] == LOGISTIC_C_REDUCED


# ------------------------------------------- calibration, threshold, risk bands

from src.train import (  # noqa: E402
    CALIBRATION,
    FN_COST_RATIO,
    THRESHOLD,
    calibrate,
    compare_calibration,
)


def test_calibration_summary_of_perfect_risks():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.98, 20000)
    y = (rng.random(p.size) < p).astype(int)  # outcomes drawn from the risks themselves
    summary = ev.calibration_summary(y, p)
    assert summary["slope"] == pytest.approx(1.0, abs=0.08)
    assert summary["intercept"] == pytest.approx(0.0, abs=0.08)
    assert summary["mean_risk"] == pytest.approx(summary["observed_rate"], abs=0.02)


def test_calibration_slope_shows_too_extreme_risks():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.random(p.size) < p).astype(int)
    logit = np.log(p / (1 - p))
    too_extreme = 1 / (1 + np.exp(-2 * logit))  # same ranking, risks pushed to 0 and 1
    assert ev.calibration_summary(y, too_extreme)["slope"] == pytest.approx(0.5, abs=0.06)


def test_calibration_table_groups_of_equal_size():
    table = ev.calibration_table([0, 0, 1, 0, 1, 1, 1, 0, 1, 1], np.linspace(0.05, 0.95, 10), n_bins=5)
    assert [row["n"] for row in table] == [2] * 5
    assert table[0]["observed_rate"] == 0.0 and table[-1]["observed_rate"] == 1.0
    assert all(a["mean_risk"] < b["mean_risk"] for a, b in zip(table, table[1:]))


def test_risk_band_table_uses_the_app_rule():
    bands = {"low_max": 0.25, "high_min": 0.75}
    table = ev.risk_band_table([0, 0, 1, 1, 1], [0.1, 0.25, 0.5, 0.75, 0.9], bands)
    assert [table[b]["n"] for b in ("low", "medium", "high")] == [1, 2, 2]  # 0.25 -> medium, 0.75 -> high
    assert table["high"]["observed_rate"] == 1.0


def test_threshold_and_bands_follow_the_cost_rule():
    assert THRESHOLD == pytest.approx(1 / (1 + FN_COST_RATIO))
    assert RISK_BANDS["low_max"] == THRESHOLD
    assert RISK_BANDS["high_min"] == pytest.approx(1 - THRESHOLD)
    assert 0 < RISK_BANDS["low_max"] < RISK_BANDS["high_min"] < 1


def test_calibrate_keeps_the_steps_explain_py_needs():
    X, y = _toy_patients(n=150)
    model = calibrate(build_logistic_regression()).fit(X, y)
    assert list(model.named_steps) == ["preprocess", "model"]
    inner = model.named_steps["model"].calibrated_classifiers_  # explain.py reads [0].estimator
    assert len(inner) == 1 and hasattr(inner[0].estimator, "coef_")
    risk = model.predict_proba(X)[:, 1]
    assert ((risk >= 0) & (risk <= 1)).all()


def test_compare_calibration_chooses_by_cv_brier():
    X, y = _toy_patients(n=150)
    results = compare_calibration(X, y)
    for result in results.values():
        best = min(("none", "sigmoid"), key=lambda method: result[method]["brier_mean"])
        assert result["chosen"] == best


def test_committed_calibration_choice_matches_the_code():
    results = json.loads((REPO_ROOT / "models" / "calibration.json").read_text())
    assert results["logistic_regression"]["chosen"] == CALIBRATION
    metrics = json.loads((REPO_ROOT / "models" / "metrics.json").read_text())
    assert metrics["threshold"] == pytest.approx(THRESHOLD)
    assert metrics["risk_bands"] == pytest.approx(RISK_BANDS)
    assert metrics["calibration"]["method"] == CALIBRATION
    rates = metrics["risk_band_rates"]["cv_out_of_fold"]
    assert rates["low"]["observed_rate"] < rates["medium"]["observed_rate"] < rates["high"]["observed_rate"]


# --------------------------------------------------------------- subgroups

from src.train import SUBGROUP_PATH, SUBGROUPS, format_subgroups, subgroup_metrics  # noqa: E402


def test_bootstrap_ci_contains_the_value_and_narrows_with_more_patients():
    rng = np.random.default_rng(3)

    def width(n):
        p = rng.uniform(0, 1, n)
        y = (rng.random(n) < p).astype(int)
        result = ev.bootstrap_metrics(y, p, n_boot=300)
        auc = result["roc_auc"]
        assert auc["low"] <= auc["value"] <= auc["high"]
        return auc["high"] - auc["low"]

    assert width(1000) < width(60)


def test_bootstrap_is_reproducible():
    y, p = [0, 1, 0, 1, 1, 0, 1, 0], [0.2, 0.7, 0.4, 0.9, 0.6, 0.1, 0.3, 0.5]
    assert ev.bootstrap_metrics(y, p, n_boot=200) == ev.bootstrap_metrics(y, p, n_boot=200)


def test_subgroup_metrics_cover_every_group():
    X, y = _toy_patients(n=200)
    risk = train_logistic_regression(X, y).predict_proba(X)[:, 1]
    results = subgroup_metrics(X, y, risk, n_boot=100)

    assert list(results) == ["all", *SUBGROUPS]
    assert results["women"]["n"] + results["men"]["n"] == results["all"]["n"] == 200
    assert results["age_under_55"]["n"] + results["age_55_and_over"]["n"] == 200
    assert results["women"]["n_disease"] == int(y[X["sex"] == 0].sum())
    assert "women" in format_subgroups(results)


def test_committed_subgroup_metrics():
    results = json.loads(SUBGROUP_PATH.read_text())
    assert set(results) == {"all", *SUBGROUPS}
    assert results["all"]["n"] == 227  # out-of-fold risks of the whole training set
    for group in results.values():
        for key in ev.SUBGROUP_KEYS:
            metric = group[key]
            assert metric["low"] <= metric["value"] <= metric["high"], key


def test_zero_r_always_answers_with_the_most_common_class():
    """46% with disease (as in Cleveland): above the 0.25 threshold, but still the smaller class."""
    X = pd.DataFrame({"age": range(100)})
    y = pd.Series([1] * 46 + [0] * 54, name="target")
    metrics = run_zero_r(X, X, y, y)
    assert (metrics["sensitivity"], metrics["specificity"]) == (0.0, 1.0)


def test_committed_zero_r_never_predicts_disease():
    zero_r = json.loads((REPO_ROOT / "models" / "metrics.json").read_text())["zero_r"]
    assert (zero_r["sensitivity"], zero_r["specificity"], zero_r["ppv"]) == (0.0, 1.0, None)


# ----------------------------------------------------------- report figures


@pytest.fixture
def agg_plots():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    yield plt
    plt.close("all")


def test_plot_roc_marks_the_threshold(agg_plots):
    y, p = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
    ax = ev.plot_roc({"model": (y, p, "#0072B2")}, threshold=0.25)
    dot = ax.lines[-1]
    assert (dot.get_xdata()[0], dot.get_ydata()[0]) == (0.5, 1.0)  # 1 of 2 healthy flagged, both ill found
    assert "0.75" in ax.get_legend().get_texts()[-1].get_text()


def test_plot_subgroups_draws_every_group(agg_plots):
    results = json.loads(SUBGROUP_PATH.read_text())
    fig = ev.plot_subgroups(results, names={"women": "Women"})
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert len(fig.axes) == 3 and len(labels) == len(results)
    assert any(label.startswith("Women (n=71") for label in labels)
    assert "95% interval" in fig.get_supxlabel()  # readable without the text
