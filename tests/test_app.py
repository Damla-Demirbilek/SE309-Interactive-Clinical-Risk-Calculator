"""Tests for the main app page, app/app.py (owner: Zeynep Selin).

Streamlit's AppTest runs the page without a browser. The last two tests cover
the two improvements from the usability walkthrough (docs/usability/findings.md):
F1, a value outside the form range gets the message from validation.py, and
F2, an old result is not shown next to changed values.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.schema import FEATURES

APP_DIR = Path(__file__).resolve().parents[1] / "app"

# card C of the usability test (docs/usability/scenarios.md)
CARD_C = dict(age=56, sex=1, cp=2, trestbps=135, chol=240, fbs=0, restecg=0,
              thalach=148, exang=0, oldpeak=1.0, slope=2, ca=0, thal=3)


@pytest.fixture(autouse=True)
def app_dir_on_path(monkeypatch):
    # "streamlit run" puts app/ on the path, so app.py can import risk and
    # validation; AppTest does not. Only during these tests, so that
    # "from app.risk import ..." in the other test files keeps working.
    monkeypatch.syspath_prepend(str(APP_DIR))


def start():
    return AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=60).run()


def fill(app, patient):
    for name, value in patient.items():
        if FEATURES[name]["type"] == "numeric":
            app.number_input(key=name).set_value(value)
        else:
            app.selectbox(key=name).set_value(value)
    return app.run()


def calculate(app):
    return app.button[0].click().run()


def error_lines(app):
    return [m.value for m in app.markdown if m.value.startswith("- ")]


def test_app_starts_without_result():
    app = start()
    assert not app.exception
    assert app.title[0].value == "Interactive Clinical Risk Calculator"
    assert not app.metric


def test_card_c_gives_23_percent():
    app = calculate(fill(start(), CARD_C))
    assert not app.exception
    assert app.metric[0].value == "23%"


@pytest.mark.parametrize("name", [n for n, info in FEATURES.items() if info["type"] == "numeric"])
def test_number_fields_have_no_form_limits(name):
    # F1: with min_value / max_value the browser drops a value outside them
    # (Streamlit's own default limits are far outside any possible value)
    field = start().number_input(key=name)
    info = FEATURES[name]
    assert field.proto.min < info["possible_min"]
    assert field.proto.max > info["possible_max"]


def test_impossible_value_gets_validation_message():
    # F1: cholesterol 2400 must not be reported as missing
    app = calculate(fill(start(), {**CARD_C, "chol": 2400}))
    errors = error_lines(app)
    assert errors == ["- Serum cholesterol of 2400 mg/dl is not a possible value. "
                      "Please check for a typing error."]
    assert not app.metric


def test_old_result_is_hidden_after_a_change():
    # F2: change one value after the result, without pressing the button
    app = calculate(fill(start(), CARD_C))
    assert app.metric[0].value == "23%"

    app.selectbox(key="exang").set_value(1).run()
    assert not app.metric
    assert "Calculate risk" in app.info[0].value

    app = calculate(app)
    assert app.metric[0].value == "33%"
    assert not app.info
