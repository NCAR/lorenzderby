"""Colours and Matplotlib settings shared by every figure."""

from __future__ import annotations

#: One colour per method of the paper and of the first two experiments. Methods
#: added later are drawn in :data:`INK` and told apart by marker shape.
COLORS = {
    "TEKI": "#257de0",
    "ETKI": "#f47230",
    "UKI": "#00b894",
    "IEKF": "#f2a600",
    "SGD": "#ee7fac",
    "SGD+mom": "#008a17",
    "Adam": "#6a4ce2",
    "AdamW": "#ec4647",
    "LM": "#4d4d4d",
}
#: Text and neutral marks.
INK = "#191919"
#: Secondary text and axes.
MUTED = "#666666"
#: Grid lines.
GRID = "#e6e6e6"
#: Background of rows that a figure highlights.
SHADE = "#f1f1f1"


def use_style():
    """Select the non-interactive backend and apply the shared settings.

    Returns:
        The :mod:`matplotlib.pyplot` module, ready for drawing.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "hatch.linewidth": 0.6,
            "hatch.color": "white",
            "legend.frameon": False,
        }
    )
    return plt


def tag_panels(notes: dict, narrow=()) -> None:
    """Label panels with a bold tag and a short note above their top left corner.

    Args:
        notes: For each axes, its tag, such as ``"(a)"``, and a note.
        narrow: Axes whose note starts a little further right.
    """
    for ax, (tag, note) in notes.items():
        ax.text(
            0.0,
            1.03,
            tag,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            va="bottom",
            ha="left",
        )
        ax.text(
            0.055 if ax in narrow else 0.05,
            1.035,
            note,
            transform=ax.transAxes,
            fontsize=8,
            color=MUTED,
            va="bottom",
            ha="left",
        )
