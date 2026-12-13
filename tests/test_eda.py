"""Tests for src/eda.py. They need the real data, so they are skipped until
python data/download_data.py has been run (CI downloads it)."""

import matplotlib

matplotlib.use("Agg")

import pytest

from src import data_prep as dp
from src import eda
from src.schema import NUMERIC_FEATURES

pytestmark = pytest.mark.skipif(
    not dp.CLEVELAND_CSV.exists() or not all(p.exists() for p in dp.EXTERNAL_CSV.values()),
    reason="run python data/download_data.py first",
)


def test_centre_overview_matches_the_files():
    table = eda.centre_overview()
    assert table["patients"].tolist() == [303, 294, 123, 200]
    assert table.loc["Switzerland", "set to NaN by cleaning"] == 123


def test_five_number_summary_covers_both_classes():
    table = eda.five_number_summary(eda.load_cleveland())
    assert len(table) == 2 * len(NUMERIC_FEATURES)
    assert (table["min"] <= table["median"]).all() and (table["median"] <= table["max"]).all()


def test_missing_share_is_between_0_and_1():
    shares = eda.missing_share_by_centre()
    assert ((shares >= 0) & (shares <= 1)).all().all()
    assert shares.loc["chol", "Switzerland"] == 1


def test_figures_are_drawn():
    df = eda.load_cleveland()
    for fig in (eda.plot_numeric_by_class(df), eda.plot_disease_rate_by_category(df),
                eda.plot_missing_by_centre(eda.missing_share_by_centre())):
        assert fig.axes
