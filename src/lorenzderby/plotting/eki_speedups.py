"""Figure of the ``eki_speedups`` experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorenzderby.plotting import ranking
from lorenzderby.plotting.style import COLORS, INK, MUTED, use_style
from lorenzderby.problems import get_problem


def make_figure(settings, results: dict, target: float = 1.0) -> Path:
    """Draw cost against ensemble size, and the ranking of every method.

    Left, one panel per ensemble method: mean forward runs to the target
    against the ensemble size for each kind of covariance, at the best taper
    width for each size, next to the authors' code (from the stored results
    of the ``fig6`` experiment, with the check run added). Right: every method
    tested ranked by its cost to reach the target; the rows of the ensemble
    variants are shaded.

    Args:
        settings: Settings of the ``eki_speedups`` experiment.
        results: Its results.
        target: Target RMSE.

    Returns:
        The path of the figure, ``eki_speedups.png`` in the results directory.
    """
    from lorenzderby.experiments import eki_speedups as exp
    from lorenzderby.experiments import fig6, load_results

    plt = use_style()
    from matplotlib.lines import Line2D

    S, n = settings, get_problem(exp.PROBLEM).n
    s6, r6 = load_results("fig6", S.results_dir)

    fig = plt.figure(figsize=(17.5, 15.4))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1, 0.92], left=0.055, right=0.955, top=0.872, bottom=0.048, wspace=0.62
    )
    left = gs[0].subgridspec(len(S.methods), 1, hspace=0.14)

    # ---- (a)-(d) cost against ensemble size, one panel per method ----
    marks = {
        "localized": ("s", "-"),
        "local": ("P", (0, (1, 1.5))),
        "pooled": ("D", "-"),
        "pooled-total": ("^", (0, (4, 2))),
    }
    for i, (tag, method) in enumerate(zip("abcd", S.methods, strict=True)):
        ax = fig.add_subplot(left[i])
        colr = COLORS[method]

        def curve(pts, marker, ls, ax=ax, colr=colr):
            """Draw mean runs against ensemble size; open markers are unreliable."""
            ne, ok, runs = (np.array(x, float) for x in zip(*pts, strict=True))
            rel = ok >= S.reliable
            ax.plot(ne, runs, color=colr, lw=1.8, ls=ls, zorder=2)
            ax.scatter(
                ne[rel],
                runs[rel],
                s=52,
                marker=marker,
                color=colr,
                edgecolor="white",
                linewidth=1,
                zorder=4,
            )
            ax.scatter(
                ne[~rel],
                runs[~rel],
                s=44,
                marker=marker,
                facecolor="white",
                edgecolor=colr,
                linewidth=1.6,
                zorder=3,
            )

        def pts(variant, method=method):
            """Return size, success rate and mean runs at each ensemble size."""
            ds = [
                exp.best(S, results, method, variant, target, ne)
                for ne in S.grids[method][variant][0]
            ]
            return [(d["cfg"][2], d["ok"].mean(), d["runs"].mean()) for d in ds]

        curve(fig6.scan_eki(s6, r6, method, target, count_check_run=True), "o", "-")
        plain = pts("plain")
        ax.scatter(
            [q[0] for q in plain],
            [q[2] for q in plain],
            s=62,
            marker="x",
            color=INK,
            linewidth=1.5,
            zorder=5,
        )
        for v, (marker, ls) in marks.items():
            if v in S.grids[method]:
                curve(pts(v), marker, ls)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.85, 240)
        ax.set_ylim(5, 9000)
        ax.set_xticks(
            [1, 2, 3, 5, 8, 12, 20, 30, 40, 70, 95, 195],
            ["1", "2", "3", "5", "8", "12", "20", "30", "40", "70", "95", "195"],
        )
        ax.minorticks_off()
        ax.axvline(n, color=MUTED, lw=0.8, ls=(0, (2, 3)))
        ax.set_ylabel("Mean forward runs")
        ax.text(
            0.012,
            0.95,
            f"({tag}) {method}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            fontweight="bold",
        )
        if i == 0:
            ax.text(
                n * 0.96,
                0.97,
                "40 unknowns",
                rotation=90,
                ha="right",
                va="top",
                fontsize=8.5,
                color=MUTED,
                transform=ax.get_xaxis_transform(),
            )
            key = [
                Line2D([], [], color=INK, marker="o", lw=1.8, ms=6, label="authors' code"),
                Line2D(
                    [],
                    [],
                    color=INK,
                    marker="x",
                    lw=0,
                    ms=7,
                    mew=1.5,
                    label="this package, no taper or pooling",
                ),
                Line2D([], [], color=INK, marker="s", lw=1.8, ms=6, label="localized"),
                Line2D([], [], color=INK, marker="D", lw=1.8, ms=6, label="symmetry-pooled"),
                Line2D(
                    [],
                    [],
                    color=INK,
                    marker="^",
                    lw=1.8,
                    ms=6,
                    ls=(0, (4, 2)),
                    label="pooled incl. grid mean",
                ),
                Line2D(
                    [],
                    [],
                    color=INK,
                    marker="P",
                    lw=1.8,
                    ms=7,
                    ls=(0, (1, 1.5)),
                    label="local analysis (ETKI only)",
                ),
            ]
            ax.legend(
                handles=key,
                loc="lower left",
                bbox_to_anchor=(0, 1.02),
                ncol=3,
                fontsize=9,
                handlelength=2.6,
                columnspacing=1.6,
                borderaxespad=0,
            )
        if i < len(S.methods) - 1:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Ensemble size (model runs per iteration, before the check run)")

    # ---- (e) ranking of every method ----
    ax = fig.add_subplot(gs[1])
    rows = ranking.earlier_rows(
        S.results_dir, exp.PROBLEM, target, before="eki_speedups", count_check_run=True
    )
    rows += [(*row, True) for row in exp.ranking_rows(S, results, exp.PROBLEM, target)]
    ranking.draw(ax, rows, S.reliable, target)
    ax.set_title(
        "(e) Every method tested, 40 unknowns", fontsize=11, fontweight="bold", loc="left", pad=18
    )

    fig.suptitle(
        "Ensemble Kalman inversion with localized and symmetry-pooled covariances: "
        "Gjini et al. (2026) Lorenz-96 problem with 40 unknown forcings",
        fontsize=12.5,
        fontweight="bold",
        y=0.988,
    )
    fig.text(
        0.5,
        0.968,
        f"{S.n_experiments} experiments per setting; forward runs to reach RMSE "
        f"{target:g}; experiments that miss it count their full cost. Filled marker: "
        f"reached in at least {100 * S.reliable:.0f}% of experiments; open: fewer.\n"
        "Every run is counted, including the RMSE-check run at the ensemble mean after "
        "each iteration (also added to the authors' ensemble rows here; the plain "
        "SGD-style rows exclude it, as in the paper).\n(a)–(d) Best taper width at each "
        "ensemble size; for UKI the size is the number of sigma points.\n(e) Marker: mean; "
        "bar: 5th–95th "
        "percentile; every method at its tuned setting; shaded rows are the new ensemble "
        "variants; methods above the dashed line reach the target in at least "
        f"{100 * S.reliable:.0f}% of experiments.",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
        linespacing=1.4,
    )
    path = S.results_dir / "eki_speedups.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
