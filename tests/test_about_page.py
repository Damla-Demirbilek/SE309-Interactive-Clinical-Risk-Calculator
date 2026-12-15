"""Tests for the About / Limits page, app/pages/about_limits.py (owner: Zeynep Selin).

Streamlit's AppTest runs the page without a browser.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGE = Path(__file__).resolve().parents[1] / "app" / "pages" / "about_limits.py"


@pytest.fixture(scope="module")
def page():
    return AppTest.from_file(str(PAGE), default_timeout=30).run()


def all_text(page):
    parts = [element.value for element in page.markdown]
    parts += [element.value for element in page.error]
    parts += [element.value for element in page.caption]
    return " ".join(parts)


def test_page_runs_without_error(page):
    assert not page.exception


def test_page_has_all_sections(page):
    headers = [header.value for header in page.header]
    assert headers == [
        "What this tool is for",
        "Who the results do not apply to",
        "Data",
        "How well the model works",
        "What the risk bands mean",
        "Other limits",
    ]


def test_page_says_it_is_not_a_diagnostic_tool(page):
    assert "not** a diagnostic" in all_text(page)


def test_page_names_groups_it_does_not_apply_to(page):
    text = all_text(page)
    for group in ("without symptoms", "women", "younger than 29", "exercise test"):
        assert group in text


def test_performance_table_compares_with_zero_r(page):
    table = page.table[0].value
    assert list(table.columns) == ["Our model", "Always guess the most common class"]
    assert len(table) == 6
