"""Tests for the shared figure style (src/plot_style.py).

Skipped when Matplotlib is not installed (CI installs it with requirements.txt).
"""

import re

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")  # no screen needed

import matplotlib.pyplot as plt  # noqa: E402

from src import plot_style  # noqa: E402

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


@pytest.fixture(autouse=True)
def reset_style():
    yield
    matplotlib.rcdefaults()
    plt.close("all")


def test_apply_style_sets_shared_settings():
    plot_style.apply_style()
    rc = matplotlib.rcParams
    assert rc["axes.spines.top"] is False
    assert rc["savefig.dpi"] == plot_style.STYLE["savefig.dpi"]
    assert rc["axes.prop_cycle"].by_key()["color"][:2] == plot_style.CYCLE[:2]


def test_colours_are_valid_and_roles_are_distinct():
    for name, colour in plot_style.COLORS.items():
        assert HEX.match(colour), name
    # The three risk bands and the two contribution directions must be told apart.
    bands = {plot_style.COLORS[band] for band in ("low", "medium", "high")}
    assert len(bands) == 3
    assert plot_style.COLORS["raises_risk"] != plot_style.COLORS["lowers_risk"]
    assert plot_style.COLORS["model"] != plot_style.COLORS["baseline"]


def test_save_figure_writes_png(tmp_path):
    plot_style.apply_style()
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color=plot_style.COLORS["reference"])
    path = plot_style.save_figure(fig, "test_figure", tmp_path)

    assert path == tmp_path / "test_figure.png"
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_preview_runs(tmp_path):
    path = plot_style.preview(tmp_path)
    assert path.exists() and path.stat().st_size > 0
