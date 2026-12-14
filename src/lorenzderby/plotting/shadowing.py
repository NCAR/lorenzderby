"""Figure of the ``shadowing`` experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorenzderby.plotting import ranking
from lorenzderby.plotting.style import COLORS, INK, MUTED, use_style
from lorenzderby.problems import get_problem


def make_figure(settings, results: dict, target: float = 1.0) -> Path:
    """Draw the direction of the gradient estimates and the ranking of methods.

    Panel (a): cosine between single-shot estimates of the misfit gradient and
    a reference, at four points of the 40-unknown problem, from the stored
    verification. Panels (b) and (c): every method tested so far ranked by its
    cost to reach the target, one panel per problem; the rows that use
    least-squares shadowing are shaded, and their tick mark adds the computing
    time of the LSS solves.

    Args:
        settings: Settings of the ``shadowing`` experiment.
        results: Its results.
        target: Target RMSE of the ranking.

    Returns:
        The path of the figure, ``shadowing.png`` in the results directory.
    """
    from lorenzderby.experiments import shadowing as exp

    plt = use_style()
    S, check = settings, exp.load_check(settings)

    fig = plt.figure(figsize=(17.5, 10.2))
    gs = fig.add_gridspec(
        1, 3, width_ratios=[0.6, 1, 1], left=0.04, right=0.965, top=0.83, bottom=0.07, wspace=0.97
    )
    # ---- (a) direction of the gradient estimates ----
    sub = gs[0].subgridspec(2, 1, height_ratios=[1, 0.17], hspace=0.0)
    ax = fig.add_subplot(sub[0])
    kinds = list(check["points"][0]["cos"])
    marks = {
        kinds[0]: ("s", INK),
        kinds[1]: ("X", COLORS["LM"]),
        kinds[2]: ("D", COLORS["SGD"]),
        kinds[3]: ("o", COLORS["TEKI"]),
    }
    for gi, pt in enumerate(check["points"]):
        for ki, k in enumerate(kinds):
            y = gi + (ki - 1.5) * 0.17
            cs = np.array(pt["cos"][k])
            ax.plot(
                [cs.min(), cs.max()],
                [y, y],
                color=marks[k][1],
                lw=1.8,
                solid_capstyle="round",
                zorder=2,
            )
            ax.scatter(
                cs.mean(),
                y,
                s=64,
                marker=marks[k][0],
                color=marks[k][1],
                edgecolor="white",
                linewidth=1,
                zorder=3,
                label=k if gi == 0 else None,
            )
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(
        range(len(check["points"])),
        [pt["name"] for pt in check["points"]],
        rotation=90,
        va="center",
    )
    ax.invert_yaxis()
    ax.set_xlim(-0.78, 1.05)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cosine with reference gradient\n(marker: mean of 8; bar: range)")
    ax.set_title(
        "(a) Gradient direction, 40 unknowns", fontsize=11, fontweight="bold", loc="left", pad=18
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(-0.12, -0.115),
        fontsize=8.5,
        ncol=1,
        handletextpad=0.4,
        borderaxespad=0,
    )
    # ---- (b), (c) ranking ----
    for col, (tag, prob) in enumerate(zip("bc", S.problems, strict=True), start=1):
        ax = fig.add_subplot(gs[col])
        rows = ranking.earlier_rows(S.results_dir, prob, target, before="shadowing")
        rows += [(*row, True) for row in exp.ranking_rows(S, results, prob, target)]
        ranking.draw(ax, rows, S.reliable, target)
        ax.set_title(
            f"({tag}) {get_problem(prob).label}", fontsize=11, fontweight="bold", loc="left", pad=18
        )
    fig.suptitle(
        "Least-squares shadowing gradients, and every method tested ranked by cost to "
        f"reach RMSE {target:g}: Gjini et al. (2026) Lorenz-96 problems",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.95,
        f"(b), (c): {S.n_experiments} experiments each, every method at its "
        "tuned setting. "
        "Marker: mean; bar: 5th–95th percentile; experiments that miss the target count "
        "their full cost. Shaded rows use least-squares shadowing (LSS);\ntheir tick mark "
        "adds the computing time of the LSS solves, in forward runs. Filled marker: reaches "
        f"the target in at least {100 * S.reliable:.0f}% of experiments (above the dashed "
        "line); open: fewer.\nEnsemble and plain SGD-style counts exclude one RMSE-check "
        "run per iteration, as in the paper.",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
        linespacing=1.4,
    )
    path = S.results_dir / "shadowing.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
