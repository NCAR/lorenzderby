"""Figure of the ``lm_wide_step`` experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorenzderby.plotting.ranking import tuned_others
from lorenzderby.plotting.style import COLORS, GRID, MUTED, use_style
from lorenzderby.problems import get_problem


def make_figure(settings, results: dict) -> Path:
    """Draw success against the Jacobian step, and cost against other methods.

    One row per problem. Left: the share of experiments in which
    Levenberg-Marquardt reaches the target, against the step of the
    forward-difference Jacobian. Right: forward runs to each target for
    Levenberg-Marquardt at its tuned step and for the methods of the ``fig5``
    and ``fig6`` experiments, whose stored results are read.

    Args:
        settings: Settings of the ``lm_wide_step`` experiment.
        results: Its results.

    Returns:
        The path of the figure, ``lm_wide_step.png`` in the results directory.
    """
    from lorenzderby.experiments import lm_wide_step as exp

    plt = use_style()
    from matplotlib.lines import Line2D

    S, steps = settings, settings.forward_steps
    others, eki_methods, grad_methods = tuned_others(S.results_dir)
    methods = (*eki_methods, *grad_methods)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), width_ratios=[1, 1.25])
    fig.subplots_adjust(left=0.07, right=0.985, top=0.82, bottom=0.1, hspace=0.55, wspace=0.17)
    for row, prob in enumerate(S.problems):
        P = get_problem(prob)
        # ---- success against the Jacobian step ----
        ax = axes[row, 0]
        xs = np.arange(len(steps))
        for t, ls, mk in ((1.2, (0, (5, 1.5)), "s"), (1.0, "-", "o")):
            rate = [
                100 * exp.summarise(S, results, prob, "forward", h, t)["ok"].mean() for h in steps
            ]
            base = 100 * exp.summarise(S, results, prob, "relative", None, t)["ok"].mean()
            ax.plot(
                xs,
                rate,
                color=COLORS["LM"],
                lw=2,
                ls=ls,
                marker=mk,
                ms=6.5,
                markeredgecolor="white",
                markeredgewidth=1,
                label=f"target RMSE {t:g}",
            )
            ax.plot(
                [-1.4],
                [base],
                color=COLORS["LM"],
                ls="none",
                marker=mk,
                ms=6.5,
                markeredgecolor="white",
                markeredgewidth=1,
            )
        ax.axvline(-0.7, color=GRID, lw=1)
        ax.set_xticks([-1.4, *xs], ["default\n(paper)", *[f"{h:g}" for h in steps]])
        ax.set_xlim(-2.0, xs[-1] + 0.4)
        ax.set_ylim(-4, 105)
        ax.set_ylabel("Experiments reaching target (%)")
        ax.set_xlabel("LM Jacobian step $h$ (forward differences, whitened units)")
        if row == 0:
            ax.legend(loc="lower right", bbox_to_anchor=(0.99, 0.06), fontsize=9, handlelength=2.6)
        ax.text(
            0,
            1.04,
            f"{P.label}: does LM reach the target?",
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
        )
        # ---- cost against the other methods ----
        ax = axes[row, 1]
        names = (*methods, "LM")
        step = 0.092
        offs = (np.arange(len(names)) - (len(names) - 1) / 2) * step
        ticks = []
        for g, t in enumerate(S.targets):
            h_best, d_lm = exp.best_forward(S, results, prob, t)
            ticks.append(f"{t:g}\nLM: $h$ = {h_best:g}, reaches {100 * d_lm['ok'].mean():.0f}%")
            for j, m in enumerate(names):
                d = d_lm if m == "LM" else others[prob][(m, t)]
                lo, hi = np.percentile(d["runs"], [5, 95])
                x = g + offs[j]
                ax.plot([x, x], [lo, hi], color=COLORS[m], lw=1.6, solid_capstyle="round", zorder=2)
                ax.scatter(
                    x,
                    d["runs"].mean(),
                    s=62 if m == "LM" else 44,
                    zorder=3,
                    marker="X" if m == "LM" else ("D" if m in grad_methods else "o"),
                    color=COLORS[m],
                    edgecolor="white",
                    linewidth=1,
                )
        ax.set_yscale("log")
        ax.set_xticks(range(len(S.targets)), ticks)
        ax.tick_params(axis="x", labelsize=9)
        ax.set_xlim(-0.55, len(S.targets) - 0.45)
        ax.set_xlabel("Target RMSE")
        ax.set_ylabel("Forward model runs")
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
        ax.text(
            0,
            1.04,
            f"{P.label}: cost to reach the target",
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
        )
    handles = [
        Line2D(
            [],
            [],
            ls="none",
            ms=7,
            color=COLORS[m],
            markeredgecolor="white",
            marker="D" if m in grad_methods else "o",
            label=m,
        )
        for m in methods
    ]
    handles.append(
        Line2D(
            [],
            [],
            ls="none",
            ms=9,
            marker="X",
            color=COLORS["LM"],
            markeredgecolor="white",
            label="LM, wide step",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.915),
        columnspacing=1.4,
        handletextpad=0.3,
    )
    fig.suptitle(
        "Levenberg-Marquardt with a wide finite-difference Jacobian step on the "
        "Gjini et al. (2026) Lorenz-96 problems",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.955,
        f"{S.n_experiments} experiments each. Right: mean and 5th–95th percentile of "
        "forward runs; LM at its best step, other methods at their tuned settings; "
        "experiments that miss the target count their full cost.\nLM's count includes "
        "every run it makes; the other methods exclude one RMSE-check run per "
        "iteration, as in the paper.",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
        linespacing=1.4,
    )
    path = S.results_dir / "lm_wide_step.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
