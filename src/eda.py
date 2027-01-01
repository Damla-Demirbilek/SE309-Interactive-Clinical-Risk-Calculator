"""Exploratory data analysis (notebook section 4).

Tables and figures used in the notebook and the data note. Statistics are
computed on the whole Cleveland file only to describe it; nothing here is
used to train the model.

Run from the repo root, after `python data/download_data.py`:
    python -m src.eda     # prints every table, saves the figures to images/
"""

import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_prep import (
    CLEVELAND_CSV,
    EXTERNAL_CSV,
    clean_values,
    count_cleaned,
    load_raw,
    make_target,
)
from src.plot_style import COLORS, apply_style, save_figure
from src.schema import CATEGORICAL_FEATURES, FEATURE_NAMES, FEATURES, NUMERIC_FEATURES, TARGET

CENTRE_NAMES = {
    "cleveland": "Cleveland",
    "hungary": "Hungary",
    "switzerland": "Switzerland",
    "va": "VA Long Beach",
}


def load_cleveland():
    """Cleveland after cleaning, with the binary target (not split)."""
    return make_target(clean_values(load_raw(CLEVELAND_CSV)))


def label(name):
    """Short axis label with the unit, e.g. 'Serum cholesterol (mg/dl)'."""
    unit = FEATURES[name]["unit"]
    return f"{FEATURES[name]['label']} ({unit})" if unit else FEATURES[name]["label"]


# ------------------------------------------------------------------- tables

def five_number_summary(df):
    """Min, Q1, median, Q3, max and missing count of each numeric variable, by class."""
    rows = []
    for name in NUMERIC_FEATURES:
        # one row for patients without disease and one for patients with disease
        for target, group in df.groupby(TARGET):
            q = group[name].quantile([0, 0.25, 0.5, 0.75, 1])
            rows.append({
                "variable": name,
                "group": "disease" if target == 1 else "no disease",
                "n": group[name].notna().sum(),
                "min": q[0], "Q1": q[0.25], "median": q[0.5], "Q3": q[0.75], "max": q[1],
                "missing": group[name].isna().sum(),
            })
    return pd.DataFrame(rows).set_index(["variable", "group"]).round(1)


def disease_rate_by_category(df):
    """For each categorical variable: patients and share with disease in every category."""
    rows = []
    for name in CATEGORICAL_FEATURES:
        for code, text in FEATURES[name]["options"].items():
            group = df[df[name] == code]  # patients in this category
            rows.append({
                "variable": name,
                "category": text,
                "patients": len(group),
                "disease rate": round(group[TARGET].mean(), 2) if len(group) else np.nan,
            })
    return pd.DataFrame(rows).set_index(["variable", "category"])


def outside_form_range(df):
    """Real values outside the form range (kept in the data, but the app would refuse them)."""
    rows = {}
    for name in NUMERIC_FEATURES:
        info = FEATURES[name]
        # count real values the app form would refuse (below min or above max)
        low = int((df[name] < info["min"]).sum())
        high = int((df[name] > info["max"]).sum())
        if low or high:
            rows[name] = {"below form min": low, "above form max": high,
                          "form range": f"{info['min']}–{info['max']}"}
    return pd.DataFrame(rows).T


def centre_overview():
    """One row per centre: size, disease rate, women, missing values and cleaned values."""
    paths = {"cleveland": CLEVELAND_CSV, **EXTERNAL_CSV}
    rows = []
    for centre, path in paths.items():
        raw = load_raw(path)
        cleaned = clean_values(raw)  # to count the impossible values, e.g. cholesterol 0
        rows.append({
            "centre": CENTRE_NAMES[centre],
            "patients": len(raw),
            "disease rate": round((raw["num"] > 0).mean(), 2),
            "women": int((raw["sex"] == 0).sum()),
            "duplicate rows": int(raw.duplicated().sum()),
            "missing (?)": int(raw[FEATURE_NAMES].isna().sum().sum()),
            "set to NaN by cleaning": sum(count_cleaned(raw, cleaned).values()),
        })
    return pd.DataFrame(rows).set_index("centre")


def missing_share_by_centre():
    """Share of missing values per variable and centre, after cleaning (0–1)."""
    paths = {"cleveland": CLEVELAND_CSV, **EXTERNAL_CSV}
    shares = {
        CENTRE_NAMES[centre]: clean_values(load_raw(path))[FEATURE_NAMES].isna().mean()
        for centre, path in paths.items()
    }
    return pd.DataFrame(shares)


# ------------------------------------------------------------------ figures

def plot_numeric_by_class(df):
    """Box plots of the five numeric variables, disease vs no disease."""
    fig, axes = plt.subplots(1, len(NUMERIC_FEATURES), figsize=(13, 3.8))
    for ax, name in zip(axes, NUMERIC_FEATURES):
        groups = [df.loc[df[TARGET] == t, name].dropna() for t in (0, 1)]
        box = ax.boxplot(groups, patch_artist=True, widths=0.6,
                         medianprops={"color": COLORS["reference"], "linewidth": 1.5})
        for patch, colour in zip(box["boxes"], (COLORS["no_disease"], COLORS["disease"])):
            patch.set_facecolor(colour)
        ax.set_xticks([1, 2], ["No disease", "Disease"])
        ax.set_title(textwrap.fill(label(name), 22), fontsize=10)
    fig.suptitle("Cleveland: numeric variables by class (n = %d)" % len(df))
    fig.tight_layout()
    return fig


def plot_disease_rate_by_category(df, names=("cp", "exang", "thal", "ca", "slope", "sex")):
    """Share of patients with disease in each category of six categorical variables."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    overall = df[TARGET].mean()  # drawn as a dashed line, so each bar can be compared with it
    for ax, name in zip(axes.flat, names):
        options = FEATURES[name]["options"]
        rates = [df.loc[df[name] == code, TARGET].mean() for code in options]
        counts = [(df[name] == code).sum() for code in options]
        bars = ax.bar(range(len(options)), rates, color=COLORS["disease"])
        ax.axhline(overall, color=COLORS["reference"], linestyle="--", linewidth=1,
                   label=f"all patients ({overall:.0%})")
        ax.set_xticks(range(len(options)), list(options.values()), rotation=20, ha="right")
        for bar, n in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, 0.02, f"n={n}",
                    ha="center", va="bottom", fontsize=8, color="white")
        ax.set_ylim(0, 1)
        ax.set_title(label(name), fontsize=10)
        ax.set_ylabel("Share with disease")
    axes.flat[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Cleveland: share of patients with heart disease by category")
    fig.tight_layout()
    return fig


def plot_missing_by_centre(shares):
    """Heat map of the missing share per variable and centre, after cleaning."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    # darker cell = more missing values in this variable and centre
    image = ax.imshow(shares.values, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(shares.shape[1]), shares.columns)
    ax.set_yticks(range(shares.shape[0]), shares.index)
    for i in range(shares.shape[0]):
        for j in range(shares.shape[1]):
            value = shares.iat[i, j]
            if value > 0:
                text = f"{value:.0%}" if value >= 0.01 else "<1%"
                ax.text(j, i, text, ha="center", va="center", fontsize=8,
                        color="white" if value > 0.5 else "black")
    fig.colorbar(image, ax=ax, label="Share missing")
    ax.set_title("Missing values per variable and centre (after cleaning)")
    fig.tight_layout()
    return fig


def main():
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    apply_style()
    df = load_cleveland()

    # print the tables used in notebook section 4, then save the three figures to images/
    print("== Centres\n", centre_overview(), "\n")
    print("== Five-number summary, Cleveland\n", five_number_summary(df), "\n")
    print("== Disease rate by category, Cleveland\n", disease_rate_by_category(df), "\n")
    outside = outside_form_range(df)
    print("== Real values outside the form range, Cleveland\n", "none" if outside.empty else outside, "\n")
    shares = missing_share_by_centre()
    print("== Missing share after cleaning (%), variables with any missing\n",
          (shares[shares.sum(axis=1) > 0] * 100).round(1), "\n")

    for name, fig in [
        ("eda_numeric_by_class", plot_numeric_by_class(df)),
        ("eda_disease_rate_by_category", plot_disease_rate_by_category(df)),
        ("eda_missing_by_centre", plot_missing_by_centre(shares)),
    ]:
        print("saved", save_figure(fig, name))
        plt.close(fig)


if __name__ == "__main__":
    main()
