"""Tests for src/usability.py with made-up answer rows (not real sessions)."""

import pandas as pd
import pytest

from src.usability import (
    SUS_ITEMS,
    check_results,
    load_results,
    plot_sus,
    plot_tasks,
    sus_score,
    sus_scores,
    sus_summary,
    task_table,
)


def _rows():
    """Two invented rows, only to test the code."""
    base = {"programme": "test", "date": "2026-12-15", "errors": 0,
            "t1_result": "S", "t1_time_s": 60, "t2_result": "S", "t3_result": "H",
            "t4_result": "S", "t4_time_s": 20, "t5_result": "F", "t6_result": "S"}
    best = dict(base, participant="X1", **dict(zip(SUS_ITEMS, [5, 1] * 5)))
    mid = dict(base, participant="X2", t1_time_s=100, t3_result="S", **dict(zip(SUS_ITEMS, [3] * 10)))
    return pd.DataFrame([best, mid]).set_index("participant")


def test_sus_score_known_values():
    assert sus_score([5, 1] * 5) == 100      # best answers
    assert sus_score([1, 5] * 5) == 0        # worst answers
    assert sus_score([3] * 10) == 50         # all neutral
    assert sus_score([4, 2, 4, 2, 4, 2, 4, 2, 4, 2]) == 75


@pytest.mark.parametrize("answers", [[3] * 9, [0] + [3] * 9, [6] + [3] * 9])
def test_sus_score_rejects_bad_answers(answers):
    with pytest.raises(ValueError):
        sus_score(answers)


def test_scores_and_summary():
    df = _rows()
    assert list(sus_scores(df)) == [100, 50]
    assert sus_summary(df) == {"n": 2, "mean": 75.0, "median": 75.0, "min": 50.0, "max": 100.0}


def test_task_table_counts_and_times():
    table = task_table(_rows())
    assert table.loc["T1 Enter patient A", "Success"] == 2
    assert table.loc["T1 Enter patient A", "Median time (s)"] == 80
    assert table.loc["T3 Top two factors", "With help"] == 1
    assert table.loc["T5 Effect of one change", "Failure"] == 2
    assert (table[["Success", "With help", "Failure"]].sum(axis=1) == 2).all()


def test_check_results_rejects_wrong_codes():
    df = _rows().reset_index()
    df.loc[0, "t2_result"] = "yes"
    with pytest.raises(ValueError):
        check_results(df)
    df = _rows().reset_index()
    df.loc[1, "sus4"] = 7
    with pytest.raises(ValueError):
        check_results(df)


def test_load_results_round_trip(tmp_path):
    path = tmp_path / "results.csv"
    _rows().reset_index().to_csv(path, index=False)
    assert list(load_results(path).index) == ["X1", "X2"]


def test_figures():
    import matplotlib

    matplotlib.use("Agg")
    assert len(plot_sus(_rows()).axes) == 1
    assert len(plot_tasks(_rows()).axes) == 1
