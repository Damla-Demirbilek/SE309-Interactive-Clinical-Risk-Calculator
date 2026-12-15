"""About / Limits page: what the calculator is for, who it is not for, and how well it works.

Streamlit shows every file in app/pages/ as an extra page in the sidebar.
The performance numbers are read from models/metrics.json, so the page
stays correct when the model is retrained.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

METRICS_PATH = Path(__file__).resolve().parents[2] / "models" / "metrics.json"


def load_metrics(path=METRICS_PATH):
    with open(path) as f:
        return json.load(f)


def format_value(value, kind):
    # metrics.json writes a metric that cannot be computed as null
    if value is None:
        return "n/a"
    if kind == "percent":
        return f"{value:.0%}"
    return f"{value:.{kind}f}"   # kind = number of decimals


def show_intended_use():
    st.header("What this tool is for")
    st.write(
        "This calculator is a student project for the course SE309. It shows how a "
        "machine learning model estimates the chance of coronary heart disease from "
        "13 routine clinical values, and which values raise or lower that estimate."
    )
    st.error(
        "It is **not** a diagnostic or treatment tool. Do not use it to make decisions "
        "about a real patient. If you are worried about your heart, talk to a doctor.",
        icon="⛔",
    )


def show_who_not_for():
    st.header("Who the results do not apply to")
    st.write(
        "The model learned from adults with chest pain who were **referred for coronary "
        "angiography** at the Cleveland Clinic in the 1980s. It says nothing reliable about:"
    )
    st.markdown(
        "- people without symptoms, or a general screening population "
        "(their real risk is much lower than in the training data)\n"
        "- children and adults younger than 29 or older than 77\n"
        "- women: only 97 of the 303 Cleveland patients were women, so results for women are less certain\n"
        "- patients who cannot do an exercise test (several inputs come from it)\n"
        "- patients from other countries or health systems, and people seen today: "
        "the data are about 40 years old"
    )


def show_data_source():
    st.header("Data")
    st.markdown(
        "- **Dataset:** UCI Heart Disease, Cleveland part (303 patients, 46% with heart disease)\n"
        "- **Label:** heart disease = more than 50% narrowing of a major coronary vessel "
        "on angiography\n"
        "- **Creators:** Janosi, Steinbrunn, Pfisterer and Detrano (1989), licence CC BY 4.0\n"
        "- **Link:** https://archive.ics.uci.edu/dataset/45/heart+disease"
    )
    st.caption(
        "The data contain no names or other direct identifiers. "
        "The values you enter in the form are not saved."
    )


def show_performance(metrics):
    st.header("How well the model works")
    st.write(
        f"Model: {metrics['model'].replace('_', ' ')}. Tested on {metrics['n_test']} "
        "Cleveland patients that the model did not see during training. "
        f"A patient counts as \"predicted disease\" when the risk is {metrics['threshold']:.0%} or more."
    )

    zero_r = metrics.get("zero_r", {})
    rows = [
        ("ROC-AUC (ranking, 0.5 = guessing, 1 = perfect)", "roc_auc", 2),
        ("Sensitivity (patients with disease that are found)", "sensitivity", "percent"),
        ("Specificity (patients without disease that are cleared)", "specificity", "percent"),
        ("PPV (flagged patients who really have disease)", "ppv", "percent"),
        ("NPV (cleared patients who really are healthy)", "npv", "percent"),
        ("Brier score (error of the risk %, 0 = perfect)", "brier", 3),
    ]
    table = []
    for label, key, kind in rows:
        table.append({
            "Measure": label,
            "Our model": format_value(metrics.get(key), kind),
            "Always guess the most common class": format_value(zero_r.get(key), kind),
        })
    # "Measure" as the index, so the table has no 0, 1, 2 ... column
    st.table(pd.DataFrame(table).set_index("Measure"))
    st.caption(
        "The test set is small, so these numbers are uncertain. "
        "Results in three other hospitals (Hungary, Switzerland, USA) are in the project report."
    )


def show_bands(metrics):
    bands = metrics.get("risk_bands")
    if not bands:
        return
    st.header("What the risk bands mean")
    low = bands["low_max"]
    high = bands["high_min"]
    st.markdown(
        f"- **Low:** below {low:.0%}\n"
        f"- **Medium:** {low:.0%} to {high:.0%}\n"
        f"- **High:** {high:.0%} or more"
    )
    st.write(
        "A low band does not mean that a patient is healthy, and a high band does not "
        "mean that a patient has heart disease. The bands only group similar estimates."
    )


def show_other_limits():
    st.header("Other limits")
    st.markdown(
        "- The risk is an estimate for a group of similar patients, not a fact about one person.\n"
        "- Two inputs (vessels coloured by fluoroscopy, thallium test) come from tests "
        "that are not done at a first visit; the model leans on them.\n"
        "- The explanation shows how the model uses each value, not what causes heart disease.\n"
        "- The model has not been checked by doctors or approved for clinical use."
    )


def main():
    st.set_page_config(page_title="About / Limits", page_icon="ℹ️", layout="centered")
    st.title("About / Limits")
    metrics = load_metrics()
    show_intended_use()
    show_who_not_for()
    show_data_source()
    show_performance(metrics)
    show_bands(metrics)
    show_other_limits()


main()
