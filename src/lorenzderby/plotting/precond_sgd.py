"""Figure of the ``precond_sgd`` experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorenzderby.plotting.ranking import tuned_others
from lorenzderby.plotting.style import COLORS, INK, MUTED, use_style
from lorenzderby.problems import get_problem


def make_figure(settings, results: dict) -> Path:
    """Draw success against the Jacobian step, and cost against other methods.

    One row per problem. Left: the share of experiments in which the
    Jacobian-gradient variant reaches the target, against the step of its
    Jacobian, with Levenberg-Marquardt for comparison. Right: forward runs to
    each target for the three variants and for the methods of the ``fig5``,
    ``fig6`` and ``lm_wide_step`` experiments, whose stored results are read.
    The variants share the ink colour and are told apart by marker shape.

    Args:
        settings: Settings of the ``precond_sgd`` experiment.
        results: Its results.

    Returns:
        The path of the figure, ``precond_sgd.png`` in the results directory.
    """
    from lorenzderby.experiments import lm_wide_step, load_results
    from lorenzderby.experiments import precond_sgd as exp

    plt = use_style()
    from matplotlib.lines import Line2D

    S = settings
    others, eki_methods, grad_methods = tuned_others(S.results_dir)
    s_lm, r_lm = load_results("lm_wide_step", S.results_dir)
    old = (*eki_methods, *grad_methods)
    mark = {"LM": "X", **{v: exp.MARKERS[v][0] for v in exp.VARIANTS}}
    size = {"LM": 60, **{v: exp.MARKERS[v][1] for v in exp.VARIANTS}}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), width_ratios=[1, 1.45])
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.085, hspace=0.5, wspace=0.15)
    for row, prob in enumerate(S.problems):
        P, steps = get_problem(prob), S.jacobian_steps(prob)
        # ---- Jacobian-gradient variant: success against the Jacobian step ----
        ax = axes[row, 0]
        xs = np.arange(len(steps))
        for t, ls, mk in ((1.2, (0, (5, 1.5)), "s"), (1.0, "-", "o")):
            rate = [
                100 * exp.best(S, results, prob, "jacobian", t, hj)["ok"].mean() for hj in steps
            ]
            ax.plot(
                xs,
                rate,
                color=INK,
                lw=2,
                ls=ls,
                marker=mk,
                ms=6.5,
                markeredgecolor="white",
                markeredgewidth=1,
                label=f"Jacobian-gradient variant, target RMSE {t:g}",
                zorder=3,
            )
        rate = [
            100 * lm_wide_step.summarise(s_lm, r_lm, prob, "forward", hj, 1.0)["ok"].mean()
            for hj in steps
        ]
        ax.plot(
            xs,
            rate,
            color="#9a9a9a",
            lw=1.6,
            marker="X",
            ms=6,
            markeredgecolor="white",
            markeredgewidth=0.8,
            label="LM, target RMSE 1",
            zorder=2,
        )
        ax.set_xticks(xs, [f"{h:g}" for h in steps])
        ax.set_ylim(-4, 105)
        ax.set_ylabel("Experiments reaching target (%)")
        ax.set_xlabel("Jacobian step $h_J$ (whitened units); best learning rate at each step")
        if row == 0:
            ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.04), fontsize=8, handlelength=2.6)
        ax.text(
            0,
            1.04,
            f"{P.label}: does it reach the target?",
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
        )
        # ---- cost against the other methods ----
        ax = axes[row, 1]
        names = (*old, "LM", *exp.VARIANTS)
        offs = (np.arange(len(names)) - (len(names) - 1) / 2) * 0.072
        for g, t in enumerate(S.targets):
            for j, m in enumerate(names):
                if m == "LM":
                    d = lm_wide_step.best_forward(s_lm, r_lm, prob, t)[1]
                elif m in exp.VARIANTS:
                    d = exp.best(S, results, prob, m, t)
                else:
                    d = others[prob][(m, t)]
                col = COLORS.get(m, INK)
                lo, hi = np.percentile(d["runs"], [5, 95])
                x = g + offs[j]
                ax.plot([x, x], [lo, hi], color=col, lw=1.6, solid_capstyle="round", zorder=2)
                reliable = d["ok"].mean() >= S.reliable
                ax.scatter(
                    x,
                    d["runs"].mean(),
                    zorder=3,
                    s=size.get(m, 44),
                    marker=mark.get(m, "D" if m in grad_methods else "o"),
                    facecolor=col if reliable else "white",
                    edgecolor="white" if reliable else col,
                    linewidth=1 if reliable else 1.5,
                )
        ax.set_yscale("log")
        ax.set_xticks(range(len(S.targets)), [f"{t:g}" for t in S.targets])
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
    h1 = [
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
        for m in old
    ]
    h1.append(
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
    h2 = [
        Line2D(
            [],
            [],
            ls="none",
            ms=13 if v == "jacobian" else 8,
            marker=mark[v],
            color=INK,
            markeredgecolor="white",
            label=exp.LABELS[v],
        )
        for v in exp.VARIANTS
    ]
    h2.append(
        Line2D(
            [],
            [],
            ls="none",
            ms=7,
            marker="o",
            markerfacecolor="white",
            markeredgecolor=MUTED,
            markeredgewidth=1.5,
            label=f"open marker: reaches target in < {100 * S.reliable:.0f}% of experiments",
        )
    )
    fig.legend(
        handles=h1,
        loc="upper center",
        ncol=len(h1),
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.925),
        columnspacing=1.4,
        handletextpad=0.3,
    )
    fig.legend(
        handles=h2,
        loc="upper center",
        ncol=len(h2),
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.89),
        columnspacing=1.4,
        handletextpad=0.3,
    )
    fig.suptitle(
        "SGD preconditioned with a frozen Gauss-Newton Hessian on the "
        "Gjini et al. (2026) Lorenz-96 problems",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.955,
        f"{S.n_experiments} experiments each. Right: mean and 5th–95th percentile of "
        "forward runs at each method's tuned setting; experiments that miss the target "
        "count their full cost.\nPreconditioned SGD and LM count every run (Jacobian "
        "included); the ensemble and plain SGD-style methods exclude one RMSE-check run "
        "per iteration, as in the paper.",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
        linespacing=1.4,
    )
    path = S.results_dir / "precond_sgd.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
