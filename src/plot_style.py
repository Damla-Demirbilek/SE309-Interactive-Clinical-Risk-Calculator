"""Shared figure style, so every figure in the report, notebook and README looks the same.

Usage (docs/interfaces.md, section 8):

    from src.plot_style import apply_style, COLORS, save_figure
    apply_style()                       # once, before drawing
    fig, ax = plt.subplots()
    ax.plot(x, y, color=COLORS["model"], label="Logistic regression")
    save_figure(fig, "roc_curve")       # -> images/roc_curve.png

Colours come from the Okabe-Ito palette, which stays readable for people with
colour blindness and in black-and-white print. Use the named colours so the
same thing has the same colour in every figure (e.g. ZeroR is always grey,
"raises the risk" is always red-orange).

Preview of the colours: python -m src.plot_style  (writes images/style_preview.png)
"""

from pathlib import Path

import matplotlib

REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGES_DIR = REPO_ROOT / "images"

# Okabe-Ito colour-blind-safe palette.
OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "sky_blue": "#56B4E9",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black": "#000000",
}
GREY = "#999999"

# Named roles: one meaning, one colour, in every figure.
COLORS = {
    # models
    "model": OKABE_ITO["blue"],          # the risk model (logistic regression)
    "comparison": OKABE_ITO["orange"],   # random forest / gradient boosting
    "reduced": OKABE_ITO["purple"],      # reduced model without ca, thal, slope
    "baseline": GREY,                    # ZeroR
    "reference": OKABE_ITO["black"],     # chance line, perfect calibration line
    # risk bands (app and report)
    "low": OKABE_ITO["green"],
    "medium": OKABE_ITO["orange"],
    "high": OKABE_ITO["vermillion"],
    # explanations: contribution of a variable
    "raises_risk": OKABE_ITO["vermillion"],
    "lowers_risk": OKABE_ITO["blue"],
    # data and subgroups
    "disease": OKABE_ITO["vermillion"],
    "no_disease": OKABE_ITO["sky_blue"],
    "women": OKABE_ITO["purple"],
    "men": OKABE_ITO["green"],
}

# Order used when a figure just needs "the next colour".
CYCLE = [
    OKABE_ITO["blue"],
    OKABE_ITO["orange"],
    OKABE_ITO["green"],
    OKABE_ITO["vermillion"],
    OKABE_ITO["purple"],
    OKABE_ITO["sky_blue"],
    GREY,
]

STYLE = {
    "figure.figsize": (6.4, 4.4),
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",  # ships with Matplotlib: the same font in Colab, CI and laptops
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#E5E5E5",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.prop_cycle": matplotlib.cycler(color=CYCLE),
    "lines.linewidth": 2.0,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
}


def apply_style():
    """Set the shared Matplotlib style. Call once, before drawing."""
    matplotlib.rcParams.update(STYLE)


def save_figure(fig, name, folder=IMAGES_DIR):
    """Save a figure as images/<name>.png with the shared settings and return the path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.png"
    fig.savefig(path)
    return path


def preview(folder=IMAGES_DIR):
    """Draw every named colour on one figure, to check the style by eye."""
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    names = list(COLORS)
    ax.barh(names, [1] * len(names), color=[COLORS[name] for name in names])
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.grid(False)
    ax.set_title("SE309-25 figure colours (Okabe-Ito)")
    path = save_figure(fig, "style_preview", folder)
    plt.close(fig)
    return path


if __name__ == "__main__":
    print(f"Saved {preview().relative_to(REPO_ROOT)}")
