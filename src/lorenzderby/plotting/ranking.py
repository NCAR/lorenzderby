"""The ranking of every method tested, a panel several figures share.

Each experiment adds methods to the race. Its module exposes
``ranking_rows(settings, results, problem, target)``, which returns one
``(label, summary, colour)`` per method at its tuned setting. The figures of
the later experiments rank those rows together with their own.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lorenzderby.plotting.style import COLORS, INK, MUTED, SHADE
from lorenzderby.tuning import is_reliable

#: Experiments after ``fig5`` and ``fig6``, in the order they join the ranking.
CHAIN = ("lm_wide_step", "precond_sgd", "emulators", "lbfgs", "shadowing", "eki_speedups")
#: Shorter forms of long row labels.
SHORT = {
    "Precond. SGD, whitened random directions": "Precond. SGD, whitened random dirs.",
    "Precond. SGD, random directions": "Precond. SGD, random dirs.",
    "Emulator: symmetry-aware quadratic": "Emulator: symmetry-aware",
}


def tuned_others(results_dir: Path) -> tuple[dict, tuple[str, ...], tuple[str, ...]]:
    """Summarise the methods of the ``fig5`` and ``fig6`` experiments.

    Args:
        results_dir: Directory holding the stored results of both experiments.

    Returns:
        ``{problem: {(method, target): summary}}`` with every method at its
        tuned setting, the names of the ensemble methods, and the names of the
        SGD-style optimizers.
    """
    from lorenzderby.experiments import fig5, fig6, load_results

    s5, r5 = load_results("fig5", results_dir)
    s6, r6 = load_results("fig6", results_dir)
    others = {"const": fig5.summaries(s5, r5), "grid": fig6.summaries(s6, r6)}
    return others, s5.eki_methods, s5.grad_methods


def earlier_rows(
    results_dir: Path, prob: str, target: float, before: str, count_check_run: bool = False
) -> list[tuple]:
    """Collect the ranking rows of every experiment that precedes one.

    Args:
        results_dir: Directory holding the stored results of those experiments.
        prob: Name of the problem.
        target: Target RMSE.
        before: Name of the experiment whose figure is being drawn; rows come
            from ``fig5`` or ``fig6`` and from the experiments of
            :data:`CHAIN` before it.
        count_check_run: Add to the paper's ensemble methods the forward run
            at the ensemble mean that checks the RMSE after each iteration,
            which the paper does not count.

    Returns:
        Rows ``(label, summary, colour, False)``; the last entry says that the
        row is not highlighted.
    """
    from lorenzderby.experiments import get_experiment, load_results

    others, eki_methods, grad_methods = tuned_others(results_dir)
    rows = []
    for m in eki_methods:
        d = others[prob][(m, target)]
        if count_check_run:
            d = dict(ok=d["ok"], runs=d["iters"] * (d["ne"] + 1))
        rows.append((m, d, COLORS[m], False))
    rows += [(m, others[prob][(m, target)], COLORS[m], False) for m in grad_methods]
    for name in CHAIN[: CHAIN.index(before)]:
        module = get_experiment(name)
        settings, results = load_results(name, results_dir)
        if prob in settings.problems:
            rows += [(*row, False) for row in module.ranking_rows(settings, results, prob, target)]
    return rows


def draw(ax, rows: list[tuple], reliable: float, target: float, label_size: float = 9) -> None:
    """Draw the ranking of methods by forward runs to a target.

    Methods that reach the target reliably come first, above a dashed line,
    each group sorted by mean runs. For every method the marker shows the mean
    and the bar the 5th to 95th percentile; the success rate is written at the
    right. Highlighted rows are shaded and labelled in bold. If the summary of
    a highlighted row has a ``"compute"`` entry, a tick mark shows its mean.

    Args:
        ax: Axes to draw on.
        rows: ``(label, summary, colour, highlight)`` for each method.
        reliable: Success rate that counts as reliable.
        target: Target RMSE, for the axis label.
        label_size: Font size of the row labels.
    """
    rows = sorted(rows, key=lambda r: (not is_reliable(r[1], reliable), r[1]["runs"].mean()))
    ys = np.arange(len(rows))[::-1]
    n_rel = sum(is_reliable(r[1], reliable) for r in rows)
    for y, (_, d, colr, new) in zip(ys, rows, strict=True):
        rel = is_reliable(d, reliable)
        lo, hi = np.percentile(d["runs"], [5, 95])
        if new:
            ax.axhspan(y - 0.5, y + 0.5, color=SHADE, zorder=0, lw=0)
            if "compute" in d:
                ax.plot(
                    [d["runs"].mean(), d["compute"].mean()],
                    [y, y],
                    color=INK,
                    lw=0.9,
                    ls=(0, (1, 2)),
                    zorder=2,
                )
                ax.scatter(
                    d["compute"].mean(), y, s=46, marker="|", color=INK, linewidth=1.8, zorder=3
                )
        ax.plot([lo, hi], [y, y], color=colr, lw=1.8, solid_capstyle="round", zorder=2)
        ax.scatter(
            d["runs"].mean(),
            y,
            s=70 if new else 48,
            zorder=4,
            marker="s" if new else "o",
            facecolor=colr if rel else "white",
            edgecolor="white" if rel else colr,
            linewidth=1 if rel else 1.6,
        )
        ax.text(
            1.02,
            y,
            f"{100 * d['ok'].mean():.0f}%",
            transform=ax.get_yaxis_transform(),
            va="center",
            ha="left",
            fontsize=9,
            color=INK,
        )
    ax.axhline(len(rows) - n_rel - 0.5, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.set_yticks(ys, [SHORT.get(r[0], r[0]) for r in rows], fontsize=label_size)
    for tick, r in zip(ax.get_yticklabels(), rows, strict=True):
        tick.set_color(INK)
        tick.set_fontweight("bold" if r[3] else "normal")
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xscale("log")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel(f"Forward model runs to RMSE {target:g}")
    ax.text(
        1.02,
        len(rows) - 0.25,
        "reached",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        ha="left",
        fontsize=8.5,
        color=MUTED,
    )
