"""Tests for src/external_validation.py."""

import json

import pytest

from src import data_prep as dp
from src import external_validation as ev
from src.evaluate import METRIC_KEYS


def test_draft_has_both_models_and_three_centres():
    draft = ev.draft_metrics()
    for model in ("full", "reduced"):
        assert list(draft[model]) == ["hungary", "switzerland", "va"]


def test_draft_uses_the_same_keys_as_metrics_json():
    for centre in ev.draft_metrics()["full"].values():
        assert tuple(centre) == METRIC_KEYS


def test_saved_file_has_the_metric_keys_first():
    # models/external_metrics.json is what the app and the model card read;
    # the metrics.json keys come first, extra results (counts, calibration) after them
    saved = json.loads(ev.OUTPUT_PATH.read_text())
    for model in ("full", "reduced"):
        for centre in ev.CENTRES:
            assert tuple(saved[model][centre])[: len(METRIC_KEYS)] == METRIC_KEYS


def test_calibration_in_the_large():
    result = ev.calibration_in_the_large([0, 1, 1, 1], [0.2, 0.6, 0.6, 0.6])
    assert result == {"mean_predicted_risk": pytest.approx(0.5), "observed_rate": 0.75}


def test_threshold_comes_from_metrics_json(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"threshold": 0.4}))
    assert ev.cleveland_threshold(path) == 0.4
    assert ev.cleveland_threshold(tmp_path / "missing.json") == 0.5


def test_calibration_slope_is_one_for_a_calibrated_model():
    rng = __import__("numpy").random.default_rng(0)
    risk = rng.uniform(0.05, 0.95, 4000)
    y = (rng.uniform(size=4000) < risk).astype(int)
    result = ev.calibration_slope(y, risk)
    assert result["calibration_slope"] == pytest.approx(1, abs=0.15)
    assert result["calibration_intercept"] == pytest.approx(0, abs=0.15)


def test_bootstrap_ci_contains_the_estimate_and_is_repeatable():
    y = [0, 0, 0, 1, 1, 1, 0, 1, 1, 0] * 5
    risk = [0.1, 0.3, 0.6, 0.7, 0.8, 0.4, 0.2, 0.9, 0.55, 0.35] * 5
    first = ev.bootstrap_ci(y, risk, 0.5, n_boot=200)
    assert first == ev.bootstrap_ci(y, risk, 0.5, n_boot=200)
    for low, high in first.values():
        assert low <= high
    from src.evaluate import roc_auc

    low, high = first["roc_auc"]
    assert low <= roc_auc(y, risk) <= high


class _FixedRisk:
    """Stands in for a saved model: gives every patient the same risk."""

    def __init__(self, risk):
        self.risk = risk

    def predict_proba(self, X):
        import numpy as np

        return np.column_stack([1 - np.full(len(X), self.risk), np.full(len(X), self.risk)])


def test_missing_model_gives_nulls(monkeypatch):
    monkeypatch.setattr(ev, "load_model", lambda name: None)
    results = ev.run(threshold=0.5)
    assert results["reduced"]["va"]["roc_auc"] is None


needs_data = pytest.mark.skipif(
    not all(p.exists() for p in dp.EXTERNAL_CSV.values()),
    reason="run python data/download_data.py first",
)


@needs_data
def test_evaluate_centre_counts_and_calibration(monkeypatch):
    result = ev.evaluate_centre(_FixedRisk(0.3), "switzerland", threshold=0.5, n_boot=50)
    assert result["n_test"] == 123
    assert result["n_no_disease"] == 8
    assert result["mean_predicted_risk"] == pytest.approx(0.3)
    assert result["sensitivity"] == 0  # 0.3 is below the threshold for everyone


@needs_data
def test_centre_summary_on_real_data():
    assert ev.centre_summary("hungary")["n_patients"] == 294
    assert ev.centre_summary("switzerland")["disease_rate"] == pytest.approx(0.93, abs=0.01)
