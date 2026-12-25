"""Interactive Clinical Risk Calculator - Streamlit app.

Run from the repo root:
    streamlit run app/app.py
"""

import os
import sys

import matplotlib.pyplot as plt
import streamlit as st

# app/ is on the path when started with "streamlit run app/app.py",
# the repo root is added so that src/ can be imported too
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.explain import plot_contributions  # noqa: E402
from src.schema import FEATURES  # noqa: E402
from risk import (  # noqa: E402
    load_metrics,
    load_model,
    predict_risk,
    reasons_in_words,
    risk_band,
    top_reasons,
)
from validation import validate  # noqa: E402

APP_TITLE = "Interactive Clinical Risk Calculator"
DISCLAIMER = (
    "This tool is for educational purposes only. "
    "It is not a diagnostic or treatment tool and must not be used for medical decisions."
)
STALE_RESULT = (
    "You changed the form after the last result. "
    "Press **Calculate risk** to see the result for the new values."
)


@st.cache_resource
def get_model():
    # loaded once and kept in memory, not again on every button press
    return load_model()


@st.cache_data
def get_metrics():
    return load_metrics()


def show_header():
    st.title(APP_TITLE)
    st.caption("SE309-25 · Heart disease risk estimation (UCI Heart Disease, Cleveland)")
    st.warning(DISCLAIMER, icon="⚠️")


def show_sidebar():
    st.sidebar.header("About")
    st.sidebar.write(
        "Fill in the patient form and press **Calculate risk**. "
        "The app shows the estimated risk, the risk band and the "
        "variables that increase or decrease the risk."
    )
    metrics = get_metrics()
    st.sidebar.header("Model")
    st.sidebar.write(
        "Logistic regression trained on the UCI Heart Disease data (Cleveland). "
        f"On the {metrics['n_test']} test patients: "
        f"ROC-AUC {metrics['roc_auc']:.2f}, "
        f"sensitivity {metrics['sensitivity']:.0%}, specificity {metrics['specificity']:.0%}."
    )


def help_text(info):
    # shown when the user hovers over the "?" next to a field
    if info["type"] == "numeric":
        unit = f" {info['unit']}" if info["unit"] else ""
        return f"Allowed range: {info['min']:g} to {info['max']:g}{unit}."
    return "Choose one option."


def numeric_field(name, info):
    label = info["label"]
    if info["unit"]:
        label = f"{label} ({info['unit']})"

    # whole-number fields use step 1, decimal fields (oldpeak) use step 0.1
    is_int = isinstance(info["min"], int) and isinstance(info["max"], int)
    step = 1 if is_int else 0.1

    # no min_value / max_value: the browser would refuse a value outside them and
    # send an empty field, so "2400" would be reported as missing. validate()
    # checks the range instead and explains what is wrong (usability finding F1).
    return st.number_input(
        label,
        value=None,
        step=step,
        help=help_text(info),
        key=name,
    )


def categorical_field(name, info):
    options = list(info["options"])
    return st.selectbox(
        info["label"],
        options,
        index=None,
        format_func=lambda code: info["options"][code],
        placeholder="Choose an option",
        help=help_text(info),
        key=name,
    )


def patient_form():
    """Build the form from src/schema.py.

    Returns the current values as a dict with the keys in FEATURE_NAMES.
    The fields are not in an st.form, so the app reruns after every change
    and can see when the form no longer matches the result (usability finding F2).
    """
    st.subheader("Patient information")
    left, right = st.columns(2)
    patient = {}

    for i, (name, info) in enumerate(FEATURES.items()):
        column = left if i % 2 == 0 else right
        with column:
            if info["type"] == "numeric":
                patient[name] = numeric_field(name, info)
            else:
                patient[name] = categorical_field(name, info)

    return patient


def show_errors(errors):
    st.error("Please correct the following fields:")
    for error in errors:
        st.markdown(f"- {error}")


def show_band(band):
    # green / yellow / red box, depending on the band
    if band == "low":
        st.success("**Low risk**")
    elif band == "medium":
        st.warning("**Medium risk**")
    else:
        st.error("**High risk**")


def show_band_explanation(bands):
    low = bands["low_max"]
    high = bands["high_min"]
    st.caption(
        f"Risk bands: low = below {low:.0%}, medium = {low:.0%} to {high:.0%}, "
        f"high = {high:.0%} or more."
    )


def show_explanation(patient):
    st.subheader("What drives this estimate")
    contributions = top_reasons(get_model(), patient)
    fig = plot_contributions(contributions, values=patient, title="Top 5 variables for this patient")
    st.pyplot(fig)
    plt.close(fig)   # free the figure, Streamlit has already drawn it

    raises, lowers = reasons_in_words(contributions)
    if raises:
        st.markdown("🔴 **Raise the risk:** " + ", ".join(raises))
    if lowers:
        st.markdown("🔵 **Lower the risk:** " + ", ".join(lowers))
    st.caption(
        "Longer bars move the estimate more. This shows how the model uses each value, "
        "not what causes heart disease."
    )


def show_result(patient):
    metrics = get_metrics()
    bands = metrics["risk_bands"]
    risk = predict_risk(get_model(), patient)
    band = risk_band(risk, bands)

    st.subheader("Result")
    st.metric("Estimated risk of heart disease", f"{risk:.0%}")
    show_band(band)
    show_band_explanation(bands)
    st.write(
        f"The model estimates that about {risk:.0%} of patients with values like these "
        "have heart disease. This is an estimate from past data, not a diagnosis."
    )

    show_explanation(patient)

    with st.expander("Entered values"):
        st.json(patient)
    st.warning(DISCLAIMER, icon="⚠️")


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🫀", layout="centered")
    show_header()
    show_sidebar()

    patient = patient_form()
    if st.button("Calculate risk", type="primary"):
        # remember which values the result was calculated for
        st.session_state["calculated_for"] = dict(patient)

    calculated_for = st.session_state.get("calculated_for")
    if calculated_for is None:
        return
    if calculated_for != patient:
        # an old result next to new values would be read wrongly, so hide it
        st.info(STALE_RESULT)
        return

    is_valid, errors = validate(patient)
    if is_valid:
        show_result(patient)
    else:
        show_errors(errors)


if __name__ == "__main__":
    main()
