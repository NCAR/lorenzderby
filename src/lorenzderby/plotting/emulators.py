"""Figure of the ``emulators`` experiment."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorenzderby.emulators import EMULATORS
from lorenzderby.plotting.ranking import tuned_others
from lorenzderby.plotting.style import COLORS, INK, MUTED, use_style
from lorenzderby.problems import get_problem


def make_figure(settings, results: dict) -> Path:
    """Draw cost against the initial design size, and against other methods.

    One row per problem. Left: mean forward runs to RMSE 1 against the number
    of runs in the initial design, for each emulator. Right: forward runs to
    each target for the emulators and for the methods of the ``fig5``,
    ``fig6``, ``lm_wide_step`` and ``precond_sgd`` experiments, whose stored
    results are read. Methods added after the paper share the ink colour and
    are told apart by marker shape.

    Args:
        settings: Settings of the ``emulators`` experiment.
        results: Its results.

    Returns:
        The path of the figure, ``emulators.png`` in the results directory.
    """
    from lorenzderby.experiments import emulators as exp
    from lorenzderby.experiments import lm_wide_step, load_results, precond_sgd

    plt = use_style()
    from matplotlib.lines import Line2D

    S = settings
    others, eki_methods, grad_methods = tuned_others(S.results_dir)
    s_lm, r_lm = load_results("lm_wide_step", S.results_dir)
    s_ps, r_ps = load_results("precond_sgd", S.results_dir)
    old = (*eki_methods, *grad_methods)
    mark = {"LM": "X", "psgd": "*", **{e: exp.MARKERS[e][0] for e in EMULATORS}}
    size = {"LM": 60, "psgd": 150, **{e: exp.MARKERS[e][1] for e in EMULATORS}}
    style = {"gp": "-", "linear": (0, (5, 1.5)), "symmetric": (0, (1, 1.2))}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), width_ratios=[1, 1.45])
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.085, hspace=0.5, wspace=0.15)
    for row, prob in enumerate(S.problems):
        P, configs = get_problem(prob), S.configs[prob]
        # ---- cost against the size of the initial design ----
        ax = axes[row, 0]
        for e in EMULATORS:
            n0s = sorted({cfg[1] for cfg in configs if cfg[0] == e and cfg[3] == "gn"})
            if not n0s:
                continue
            ds = [exp.summarise(S, results, prob, (e, n0, 0, "gn"), 1.0) for n0 in n0s]
            ax.plot(n0s, [d["runs"].mean() for d in ds], color=INK, lw=1.8, ls=style[e], zorder=2)
            for n0, d in zip(n0s, ds, strict=True):
                rel = d["ok"].mean() >= S.reliable
                ax.scatter(
                    n0,
                    d["runs"].mean(),
                    s=size[e],
                    marker=mark[e],
                    zorder=3,
                    facecolor=INK if rel else "white",
                    edgecolor="white" if rel else INK,
                    linewidth=1 if rel else 1.5,
                )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = sorted({cfg[1] for cfg in configs if cfg[3] == "gn"})
        ax.set_xticks(ticks, [str(t) for t in ticks])
        yt = [
            t for t in (5, 6, 8, 10, 12, 20, 50, 100) if ax.get_ylim()[0] <= t <= ax.get_ylim()[1]
        ]
        if prob == "grid":
            yt = [t for t in yt if t in (5, 10, 20, 50, 100)]
        ax.set_yticks(yt, [str(t) for t in yt])
        ax.minorticks_off()
        lo, hi = ax.get_ylim()
        ax.plot(
            [max(ticks[0], lo), min(ticks[-1], hi)],
            [max(ticks[0], lo), min(ticks[-1], hi)],
            color=MUTED,
            lw=1,
            ls=":",
            zorder=1,
        )
        ax.set_xlabel("Initial design: forward runs at prior draws, $n_0$")
        ax.set_ylabel("Mean forward runs to RMSE 1")
        ax.text(
            0,
            1.04,
            f"{P.label}: cost against initial design size",
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
        )
        ax.text(
            0.03,
            0.93,
            "dotted: the initial design alone",
            transform=ax.transAxes,
            ha="left",
            fontsize=8,
            color=MUTED,
        )
        # ---- cost against the other methods ----
        ax = axes[row, 1]
        names = (*old, "LM", "psgd", *[e for e in EMULATORS if exp.best(S, results, prob, e, 1.0)])
        offs = (np.arange(len(names)) - (len(names) - 1) / 2) * 0.068
        for g, t in enumerate(S.targets):
            for j, mth in enumerate(names):
                if mth == "LM":
                    d = lm_wide_step.best_forward(s_lm, r_lm, prob, t)[1]
                elif mth == "psgd":
                    d = precond_sgd.best(s_ps, r_ps, prob, "jacobian", t)
                elif mth in EMULATORS:
                    d = exp.best(S, results, prob, mth, t)
                else:
                    d = others[prob][(mth, t)]
                col = COLORS.get(mth, INK)
                lo, hi = np.percentile(d["runs"], [5, 95])
                x = g + offs[j]
                ax.plot([x, x], [lo, hi], color=col, lw=1.6, solid_capstyle="round", zorder=2)
                rel = d["ok"].mean() >= S.reliable
                ax.scatter(
                    x,
                    d["runs"].mean(),
                    zorder=3,
                    s=size.get(mth, 44),
                    marker=mark.get(mth, "D" if mth in grad_methods else "o"),
                    facecolor=col if rel else "white",
                    edgecolor="white" if rel else col,
                    linewidth=1 if rel else 1.5,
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
    h1.append(
        Line2D(
            [],
            [],
            ls="none",
            ms=13,
            marker="*",
            color=INK,
            markeredgecolor="white",
            label="Precond. SGD",
        )
    )
    h2 = [
        Line2D(
            [],
            [],
            ls=style[e],
            lw=1.8,
            ms=8,
            marker=mark[e],
            color=INK,
            markeredgecolor="white",
            label=exp.LABELS[e],
        )
        for e in EMULATORS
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
        columnspacing=1.3,
        handletextpad=0.3,
    )
    fig.legend(
        handles=h2,
        loc="upper center",
        ncol=len(h2),
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.89),
        columnspacing=1.6,
        handlelength=3.2,
    )
    fig.suptitle(
        "Emulate, then optimise the emulator with gradients: "
        "Gjini et al. (2026) Lorenz-96 problems",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.955,
        f"{S.n_experiments} experiments each. Left: emulators refitted after each check "
        "run, no extra runs per round. Right: mean and 5th–95th percentile of forward runs "
        "at each method's tuned setting.\nEmulators, preconditioned SGD and LM count every "
        "run; the ensemble and plain SGD-style methods exclude one RMSE-check run per "
        "iteration, as in the paper.",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
        linespacing=1.4,
    )
    path = S.results_dir / "emulators.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
