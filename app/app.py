"""Interactive Clinical Risk Calculator - Streamlit app (skeleton).

Run from the repo root:
    streamlit run app/app.py
"""

import streamlit as st

APP_TITLE = "Interactive Clinical Risk Calculator"
DISCLAIMER = (
    "This tool is for educational purposes only. "
    "It is not a diagnostic or treatment tool."
)


def show_header():
    st.title(APP_TITLE)
    st.caption("SE309-25 · Heart disease risk estimation (UCI Heart Disease, Cleveland)")
    st.warning(DISCLAIMER)


def show_sidebar():
    st.sidebar.header("About")
    st.sidebar.write(
        "Fill in the patient form and press **Calculate risk**. "
        "The app shows the estimated risk, the risk band and the "
        "variables that increase or decrease the risk."
    )
    st.sidebar.info("Model: not connected yet")


def patient_form():
    """Return the form values as a dict, or None if the form was not submitted.

    The real fields will be generated from src/schema.py.
    """
    with st.form("patient_form"):
        st.subheader("Patient information")
        age = st.number_input("Age (years)", min_value=0, max_value=120, value=50)
        sex = st.selectbox("Sex", ["Female", "Male"])
        submitted = st.form_submit_button("Calculate risk")

    if not submitted:
        return None
    return {"age": age, "sex": 1 if sex == "Male" else 0}


def show_result(patient):
    st.subheader("Result")
    st.write("Received input:", patient)
    st.info("Risk calculation will be added when the model is ready.")
    st.warning(DISCLAIMER)


def main():
    st.set_page_config(page_title=APP_TITLE, page_icon="🫀", layout="centered")
    show_header()
    show_sidebar()

    patient = patient_form()
    if patient is not None:
        show_result(patient)


if __name__ == "__main__":
    main()
