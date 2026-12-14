"""Figure of the ``fig6`` experiment: the 40-unknown race."""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from lorenzderby.plotting.style import COLORS, INK, MUTED, tag_panels, use_style
from lorenzderby.problems import get_problem


def median_history(summary: dict, grid: np.ndarray) -> np.ndarray:
    """Return the median RMSE over experiments as a function of runs spent.

    Args:
        summary: Summary of a method with the RMSE histories ``"hist"`` and
            the runs per iteration ``"per_iter"``.
        grid: Numbers of forward runs at which to evaluate the median.

    Returns:
        The median RMSE at each point of the grid; ``nan`` where fewer than
        half of the experiments have made an iteration.
    """
    curves = np.full((len(summary["hist"]), len(grid)), np.nan)
    for i, h in enumerate(summary["hist"]):
        if len(h):
            idx = np.floor(grid / summary["per_iter"]).astype(int) - 1
            ok = idx >= 0
            curves[i, ok] = h[np.minimum(idx[ok], len(h) - 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        med = np.nanmedian(curves, axis=0)
    med[np.isnan(curves).mean(0) > 0.5] = np.nan
    return med


def make_figure(settings, results: dict) -> Path:
    """Draw the six-panel figure of the 40-unknown race.

    Panels (a) to (c) repeat Figure 6 of the paper with the SGD-style
    optimizers added; (d) shows the forcing estimates of one experiment; (e)
    the error of the estimated forcing in every experiment; (f) the RMSE
    against the forward runs spent.

    Args:
        settings: Settings of the ``fig6`` experiment.
        results: Its results.

    Returns:
        The path of the figure, ``fig6.png`` in the results directory.
    """
    from lorenzderby.experiments import fig6 as exp

    plt = use_style()
    from matplotlib.lines import Line2D

    S, P = settings, get_problem("grid")
    n_exp, nx = S.n_experiments, P.n
    eki = exp.summarise_eki(S, results)
    grad = exp.summarise_grad(S, results, S.grad_methods, S.k_grid)
    exact = exp.summarise_grad(S, results, S.exact_methods, (exp.EXACT,))
    lm = results["lm"]
    methods = (*S.eki_methods, *S.grad_methods)
    stats = {**eki, **grad}
    is_grad = {m: m in S.grad_methods for m in methods}
    mark = {m: "D" if is_grad[m] else "o" for m in methods}

    fig = plt.figure(figsize=(13, 10.6))
    gs = fig.add_gridspec(
        5,
        2,
        height_ratios=[1, 1, 1, 0.5, 2.7],
        width_ratios=[1, 1.05],
        hspace=0.36,
        wspace=0.2,
        left=0.075,
        right=0.985,
        top=0.875,
        bottom=0.07,
    )
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[i, 0]) for i in range(3))
    gs_d = gs[0:3, 1].subgridspec(2, 1, hspace=0.12)
    ax_d1, ax_d2 = fig.add_subplot(gs_d[0]), fig.add_subplot(gs_d[1])
    ax_e = fig.add_subplot(gs[4, 0])
    ax_f = fig.add_subplot(gs[4, 1])

    # ---- (a), (b): mean and 5th-95th percentile, log scale -----------------
    step = 0.1
    offs = (np.arange(len(methods)) - (len(methods) - 1) / 2) * step
    offs = offs + np.where(np.arange(len(methods)) >= len(S.eki_methods), 0.03, -0.03)
    for ax, key, ylabel in ((ax_a, "runs", "Model runs"), (ax_b, "iters", "Iterations")):
        for j, m in enumerate(methods):
            for g, t in enumerate(S.targets):
                d = stats[(m, t)]
                lo, hi = np.percentile(d[key], [5, 95])
                ax.plot(
                    [g + offs[j]] * 2,
                    [lo, hi],
                    color=COLORS[m],
                    lw=1.6,
                    zorder=2,
                    solid_capstyle="round",
                )
                ax.scatter(
                    g + offs[j],
                    d[key].mean(),
                    s=46,
                    marker=mark[m],
                    zorder=3,
                    color=COLORS[m],
                    edgecolor="white",
                    linewidth=1,
                )
        ax.set_yscale("log")
        ax.set_xticks(range(len(S.targets)), [f"{t:g}" for t in S.targets])
        ax.set_xlim(-0.5, len(S.targets) - 0.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", length=0)
    # ---- (c): forward runs per iteration ------------------------------------
    bw = 0.1
    for j, m in enumerate(methods):
        for g, t in enumerate(S.targets):
            ax_c.bar(
                g + offs[j],
                stats[(m, t)]["per_iter"],
                bw * 0.84,
                color=COLORS[m],
                linewidth=0,
                hatch="////" if is_grad[m] else None,
                edgecolor="white",
            )
    ax_c.set_xticks(range(len(S.targets)), [f"{t:g}" for t in S.targets])
    ax_c.set_xlim(-0.5, len(S.targets) - 0.5)
    ax_c.set_ylabel("Runs per iteration")
    ax_c.set_xlabel("Target RMSE")
    ax_c.grid(axis="x", visible=False)
    ax_c.tick_params(axis="x", length=0)

    # ---- (d): forcing estimates of one experiment ---------------------------
    seed = 0
    xs = np.arange(nx)
    for ax, group in ((ax_d1, S.eki_methods), (ax_d2, S.grad_methods)):
        if ax is ax_d2:
            ax.plot(xs, lm[(seed,)]["phi"], color=COLORS["LM"], lw=1.2, alpha=0.8, zorder=1)
        for m in group:
            ax.plot(xs, stats[(m, 1.0)]["phi"][seed], color=COLORS[m], lw=1.7, zorder=2)
        ax.plot(xs, P.truth, color=INK, lw=1.6, ls=(0, (4, 3)), zorder=3)
        ax.set_ylabel(r"Forcing $\phi_l$")
        ax.set_xlim(0, nx - 1)
        ax.set_ylim(-1, 17.5)
    ax_d1.tick_params(labelbottom=False)
    ax_d2.set_xlabel(r"Grid index $l$")
    ax_d1.text(
        0.5,
        0.04,
        "ensemble methods",
        transform=ax_d1.transAxes,
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    ax_d2.text(
        0.5,
        0.04,
        "SGD-style optimizers, and LM (grey)",
        transform=ax_d2.transAxes,
        ha="center",
        fontsize=9,
        color=MUTED,
    )

    # ---- (e): error of the estimated forcing, every experiment --------------
    rng = np.random.default_rng(0)
    rows = [*methods, "LM"]
    x_hi = 7.0
    for i, m in enumerate(rows):
        if m == "LM":
            err = P.rms_error(np.array([lm[(s,)]["phi"] for s in S.seeds]))
            ok = np.array([lm[(s,)]["rmse"] < 1.0 for s in S.seeds])
        else:
            err, ok = P.rms_error(stats[(m, 1.0)]["phi"]), stats[(m, 1.0)]["ok"]
        fin = np.isfinite(err)
        shown = np.clip(err, 0, x_hi - 0.1)
        yy = i + rng.uniform(-0.28, 0.28, size=len(err))
        ax_e.scatter(shown[fin & ok], yy[fin & ok], s=11, color=COLORS[m], alpha=0.75, linewidth=0)
        ax_e.scatter(
            shown[fin & ~ok],
            yy[fin & ~ok],
            s=13,
            facecolor="none",
            edgecolor=COLORS[m],
            linewidth=0.8,
        )
        ax_e.text(x_hi + 0.05, i, f"{100 * ok.mean():.0f}%", va="center", ha="left", fontsize=9)
    ax_e.set_yticks(range(len(rows)), rows)
    ax_e.set_ylim(len(rows) - 0.5, -0.5)
    ax_e.set_xlim(0, x_hi)
    ax_e.grid(axis="y", visible=False)
    ax_e.tick_params(axis="y", length=0, labelcolor=INK)
    ax_e.set_xlabel(r"RMS error of the estimated forcing over the 40 grid points")
    ax_e.text(x_hi + 0.05, -0.45, "reached", ha="left", va="center", fontsize=8, color=MUTED)

    # ---- (f): RMSE against forward runs spent -------------------------------
    grid = np.unique(np.round(np.logspace(0.5, np.log10(S.max_iter * 2 * max(S.k_grid)), 400)))
    for m in methods:
        med = median_history(stats[(m, 1.0)], grid)
        ax_f.plot(
            grid, med, color=COLORS[m], lw=2, ls="-" if not is_grad[m] else (0, (5, 1.5)), zorder=3
        )
    med = median_history(exact[("Adam", 1.0)], grid)
    ax_f.plot(grid, med, color=COLORS["Adam"], lw=1.4, ls=(0, (1, 1.5)), zorder=2)
    ax_f.text(
        40,
        np.nanmax(med) * 1.08,
        "Adam with the exact (adjoint) gradient",
        fontsize=8,
        color=INK,
        va="bottom",
        ha="left",
    )
    nfev = np.median([lm[(s,)]["nfev"] for s in S.seeds])
    lm_rmse = np.median([lm[(s,)]["rmse"] for s in S.seeds])
    ax_f.scatter(
        nfev,
        lm_rmse,
        marker="X",
        s=90,
        color=COLORS["LM"],
        edgecolor="white",
        linewidth=1.2,
        zorder=4,
    )
    ax_f.text(nfev * 1.25, lm_rmse, "LM", fontsize=9, va="center")
    ax_f.axhline(1.0, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
    ax_f.text(grid[0], 0.97, "target RMSE 1", fontsize=8, color=MUTED, va="top")
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_yticks([1, 2, 3, 5, 8, 12], ["1", "2", "3", "5", "8", "12"])
    ax_f.set_ylim(0.8, 17)
    ax_f.minorticks_off()
    ax_f.set_xlabel("Forward model runs spent")
    ax_f.set_ylabel("Median RMSE of current estimate")

    tag_panels(
        {
            ax_a: ("(a)", f"mean of {n_exp} experiments; bars: 5th–95th percentile; log scale"),
            ax_b: ("(b)", ""),
            ax_c: (
                "(c)",
                "ensemble methods: optimal $n_e$;  SGD-style: 2 runs for each of "
                "the tuned $k$ random directions",
            ),
            ax_d1: ("(d)", f"one experiment (seed {seed}), target RMSE 1; dashed: true forcing"),
            ax_e: (
                "(e)",
                f"{n_exp} experiments, target RMSE 1; filled = reached, open = not "
                f"reached in {S.max_iter} iterations",
            ),
            ax_f: (
                "(f)",
                "solid: ensemble methods; dashed: SGD-style; each at its tuned setting for RMSE 1",
            ),
        },
        narrow=(ax_a, ax_b, ax_c, ax_e),
    )

    handles = [
        Line2D(
            [],
            [],
            marker=mark[m],
            ls="-" if not is_grad[m] else (0, (5, 1.5)),
            lw=2,
            ms=7,
            color=COLORS[m],
            markeredgecolor="white",
            label=m,
        )
        for m in methods
    ]
    handles.append(
        Line2D(
            [],
            [],
            marker="X",
            ls="none",
            ms=9,
            color=COLORS["LM"],
            markeredgecolor="white",
            label="LM",
        )
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        fontsize=10,
        bbox_to_anchor=(0.5, 0.95),
        columnspacing=1.6,
        handlelength=2.6,
    )
    fig.suptitle(
        "Lorenz-96 grid-based forcing race, 40 unknowns (Gjini et al. 2026, "
        "Fig. 6) with SGD-style optimizers added",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.957,
        "Ensemble methods: round markers, solid lines.  SGD-style "
        "optimizers (random-direction finite-difference gradients): diamonds, "
        "dashed lines, hatched bars.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    path = S.results_dir / "fig6.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
