"""Figure of the ``fig5`` experiment: the one-unknown race."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorenzderby.plotting.style import COLORS, GRID, INK, MUTED, tag_panels, use_style
from lorenzderby.problems import get_problem


def pick_demo_seed(settings, eki: dict, grad: dict, lm: dict) -> int:
    """Choose the experiment shown in the loss panel.

    Like the paper's example, the first experiment is taken in which
    Levenberg-Marquardt ends inside the plotted window without reaching RMSE
    1.2 and every other method ends inside the window.

    Args:
        settings: The experiment's settings.
        eki: Summaries of the ensemble methods.
        grad: Summaries of the SGD-style optimizers.
        lm: The ``lm`` group of the results.

    Returns:
        The seed of the experiment to show, 0 if none qualifies.
    """
    truth = get_problem("const").truth[0]
    for s in settings.seeds:
        ests = [eki[(m, 1.0)]["phi"][s] for m in settings.eki_methods]
        ests += [grad[(m, 1.0)]["phi"][s] for m in settings.grad_methods]
        if (
            6.7 < lm[(s,)]["phi"] < 9.3
            and lm[(s,)]["rmse"] > 1.2
            and abs(lm[(s,)]["phi"] - truth) > 0.5
            and all(np.isfinite(e) and 6.7 < e < 9.3 for e in ests)
        ):
            return s
    return 0


def make_figure(settings, results: dict) -> Path:
    """Draw the six-panel figure of the one-unknown race.

    Panels (a) to (c) repeat Figure 5 of the paper with the SGD-style
    optimizers added; (d) shows one realisation of the loss with every
    method's estimate; (e) where every experiment ends; (f) the success rate
    against the source of the gradient.

    Args:
        settings: Settings of the ``fig5`` experiment.
        results: Its results.

    Returns:
        The path of the figure, ``fig5.png`` in the results directory.
    """
    from lorenzderby.experiments import fig5 as exp

    plt = use_style()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    S, P = settings, get_problem("const")
    truth, n_exp = P.truth[0], settings.n_experiments
    eki = exp.summarise_eki(S, results)
    sweep = {h: exp.summarise_grad(S, results, h) for h in (*S.h_sweep, exp.EXACT, exp.NOISE)}
    grad = sweep[S.h_main]
    lm = results["lm"]
    methods = (*S.eki_methods, *S.grad_methods)
    stats = {**eki, **grad}
    is_grad = {m: m in S.grad_methods for m in methods}

    fig = plt.figure(figsize=(13, 10.4))
    gs = fig.add_gridspec(
        5,
        2,
        height_ratios=[1, 1, 1, 0.5, 2.6],
        width_ratios=[1, 1.05],
        hspace=0.36,
        wspace=0.2,
        left=0.075,
        right=0.985,
        top=0.875,
        bottom=0.075,
    )
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[i, 0]) for i in range(3))
    ax_d = fig.add_subplot(gs[0:3, 1])
    ax_e = fig.add_subplot(gs[4, 0])
    ax_f = fig.add_subplot(gs[4, 1])

    # ---- (a)-(c): bars, grouped by target RMSE ------------------------------
    bw = 0.105
    offs = (np.arange(len(methods)) - (len(methods) - 1) / 2) * bw
    offs = offs + np.where(np.arange(len(methods)) >= len(S.eki_methods), 0.03, -0.03)
    panels = (
        (ax_a, "runs", "Model runs"),
        (ax_b, "iters", "Iterations"),
        (ax_c, "per_iter", "Runs per iteration"),
    )
    for ax, key, ylabel in panels:
        top = 0.0
        for j, m in enumerate(methods):
            for g, t in enumerate(S.targets):
                d = stats[(m, t)]
                val = np.mean(d[key])
                ax.bar(
                    g + offs[j],
                    val,
                    bw * 0.84,
                    color=COLORS[m],
                    linewidth=0,
                    hatch="////" if is_grad[m] else None,
                    edgecolor="white",
                )
                top = max(top, val)
                if key != "per_iter":
                    lo, hi = np.percentile(d[key], [5, 95])
                    ax.plot([g + offs[j]] * 2, [lo, hi], color=INK, lw=0.9, zorder=3)
                    for e in (lo, hi):
                        ax.plot(
                            [g + offs[j] - 0.02, g + offs[j] + 0.02],
                            [e, e],
                            color=INK,
                            lw=0.9,
                            zorder=3,
                        )
        ax.set_xticks(range(len(S.targets)), [f"{t:g}" for t in S.targets])
        ax.set_ylabel(ylabel)
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
        if key != "per_iter":
            ax.set_ylim(0, top * 1.9)  # truncated, as in the paper
    ax_c.set_xlabel("Target RMSE")
    ax_c.set_yticks([0, 2, 4, 6])

    # ---- (d): one realisation of the loss and the estimates -----------------
    seed = pick_demo_seed(S, eki, grad, lm)
    phis = np.arange(6.5, 9.5, 0.01)
    ax_d.plot(phis, exp.loss_curve(10_000 + seed, phis), color="#8c8c8c", lw=0.9, zorder=1)
    np.random.seed(20_000 + seed)
    pts = [(m, stats[(m, 1.0)]["phi"][seed]) for m in methods] + [("LM", lm[(seed,)]["phi"])]
    for m, p in pts:
        v = (np.array([p]) - P.mu) / P.b_sqrt
        ax_d.scatter(
            p,
            P.misfit(v) + 0.5 * v[0] ** 2,
            s=120,
            color=COLORS[m],
            zorder=4,
            marker="X" if m == "LM" else ("D" if is_grad.get(m) else "o"),
            edgecolor="white",
            linewidth=1.5,
        )
    ax_d.axvline(truth, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax_d.text(
        truth + 0.02,
        0.985,
        "truth",
        transform=ax_d.get_xaxis_transform(),
        fontsize=8,
        color=MUTED,
        va="top",
    )
    ax_d.set_xlabel(r"Forcing $\phi$")
    ax_d.set_ylabel("Loss function")

    # ---- (e): where does every experiment end up? ---------------------------
    rng = np.random.default_rng(0)
    rows = [*methods, "LM"]
    for i, m in enumerate(rows):
        est = np.array([lm[(s,)]["phi"] for s in S.seeds]) if m == "LM" else stats[(m, 1.0)]["phi"]
        ok = (
            np.array([lm[(s,)]["rmse"] < 1.0 for s in S.seeds])
            if m == "LM"
            else stats[(m, 1.0)]["ok"]
        )
        shown = np.clip(est, 1.0, 19.0)  # beyond the axis: drawn at its edge
        yy = i + rng.uniform(-0.28, 0.28, size=len(est))
        fin = np.isfinite(est)
        ax_e.scatter(shown[fin & ok], yy[fin & ok], s=11, color=COLORS[m], alpha=0.75, linewidth=0)
        ax_e.scatter(
            shown[fin & ~ok],
            yy[fin & ~ok],
            s=13,
            facecolor="none",
            edgecolor=COLORS[m],
            linewidth=0.8,
        )
        ax_e.text(19.6, i, f"{100 * ok.mean():.0f}%", va="center", ha="left", fontsize=9)
    ax_e.axvline(truth, color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax_e.set_yticks(range(len(rows)), rows)
    ax_e.set_ylim(len(rows) - 0.5, -0.5)
    ax_e.set_xlim(0.5, 19.5)
    ax_e.grid(axis="y", visible=False)
    ax_e.tick_params(axis="y", length=0, labelcolor=INK)
    ax_e.set_xlabel(r"Final estimate of $\phi$")
    ax_e.text(19.6, -0.45, "reached", ha="left", va="center", fontsize=8, color=MUTED)

    # ---- (f): success rate against the gradient stencil ---------------------
    hs = list(S.h_sweep)
    xs = np.arange(len(hs))
    x_exact, x_noise = -1.5, -3.0
    marks = {"SGD": "o", "SGD+mom": "s", "Adam": "D", "AdamW": "^"}
    for m in S.grad_methods:
        rate = [100 * sweep[h][(m, 1.2)]["ok"].mean() for h in hs]
        ax_f.plot(
            xs,
            rate,
            color=COLORS[m],
            lw=2,
            marker=marks[m],
            ms=6.5,
            markeredgecolor="white",
            markeredgewidth=1,
            label=m,
            zorder=3,
        )
        ax_f.plot(
            [x_exact],
            [100 * sweep[exp.EXACT][(m, 1.2)]["ok"].mean()],
            color=COLORS[m],
            marker=marks[m],
            ms=6.5,
            markeredgecolor="white",
            markeredgewidth=1,
            zorder=3,
            ls="none",
        )
        if m in S.noise_methods:
            ax_f.plot(
                [x_noise],
                [100 * sweep[exp.NOISE][(m, 1.2)]["ok"].mean()],
                ls="none",
                marker=marks[m],
                ms=6.5,
                markerfacecolor="white",
                zorder=3,
                markeredgecolor=COLORS[m],
                markeredgewidth=1.5,
            )
    lm_rate = 100 * np.mean([lm[(s,)]["rmse"] < 1.2 for s in S.seeds])
    ax_f.axhline(lm_rate, color=COLORS["LM"], lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax_f.text(xs[-1] + 0.3, lm_rate + 2, "LM", color=INK, fontsize=9, ha="right", va="bottom")
    ax_f.axvline(-0.75, color=GRID, lw=1)
    ax_f.set_xticks(
        [x_noise, x_exact, *xs],
        ["noise\n(control)", "exact\n(tangent-\nlinear)", *[f"{h:g}" for h in hs]],
    )
    ax_f.set_xlim(-3.8, xs[-1] + 0.4)
    ax_f.set_ylim(-3, 105)
    ax_f.set_xlabel(
        r"Gradient source: none, exact, or finite difference of half-width $h$ "
        r"(units of $\phi$)"
    )
    ax_f.set_ylabel("Experiments reaching RMSE 1.2 (%)")
    ax_f.legend(loc="center", bbox_to_anchor=(0.66, 0.4), fontsize=9, handlelength=1.8)
    ax_f.annotate(
        f"panels (a)–(e)\nuse h = {S.h_main:g}",
        xy=(hs.index(S.h_main), 97),
        xytext=(hs.index(S.h_main) + 0.5, 72),
        ha="center",
        fontsize=8,
        color=MUTED,
        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8),
    )

    tag_panels(
        {
            ax_a: (
                "(a)",
                f"mean of {n_exp} experiments; whiskers: 5th–95th percentile (y-axis truncated)",
            ),
            ax_b: ("(b)", ""),
            ax_c: (
                "(c)",
                "ensemble methods: optimal $n_e$;  SGD-style: 2 runs per "
                "finite-difference gradient",
            ),
            ax_d: (
                "(d)",
                f"one experiment (seed {seed}), target RMSE 1; markers: final "
                "estimates at a fresh loss sample",
            ),
            ax_e: (
                "(e)",
                f"{n_exp} experiments, target RMSE 1; filled = reached, open = not "
                f"reached in {S.max_iter} iterations",
            ),
            ax_f: (
                "(f)",
                "which gradient? open markers: Adam/AdamW fed pure noise (random-walk baseline)",
            ),
        },
        narrow=(ax_a, ax_b, ax_c, ax_e),
    )

    handles = [
        Patch(
            facecolor=COLORS[m],
            edgecolor="white",
            linewidth=0,
            hatch="////" if is_grad[m] else None,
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
        handlelength=1.6,
    )
    fig.suptitle(
        "Lorenz-96 constant-forcing race (Gjini et al. 2026, Fig. 5) with "
        "SGD-style optimizers added",
        fontsize=13,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.957,
        "Ensemble methods: solid bars, round markers.  SGD-style "
        "optimizers (finite-difference gradients): hatched bars, diamond markers.",
        ha="center",
        fontsize=9,
        color=MUTED,
    )
    path = S.results_dir / "fig5.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
