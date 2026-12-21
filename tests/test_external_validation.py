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


def test_saved_file_matches_the_draft_structure():
    # models/external_metrics.json is what the app and the model card read
    saved = json.loads(ev.OUTPUT_PATH.read_text())
    for model in ("full", "reduced"):
        for centre in ev.CENTRES:
            assert tuple(saved[model][centre]) == METRIC_KEYS


@pytest.mark.skipif(
    not all(p.exists() for p in dp.EXTERNAL_CSV.values()),
    reason="run python data/download_data.py first",
)
def test_centre_summary_on_real_data():
    assert ev.centre_summary("hungary")["n_patients"] == 294
    assert ev.centre_summary("switzerland")["disease_rate"] == pytest.approx(0.93, abs=0.01)
