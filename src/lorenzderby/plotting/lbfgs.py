"""Figure of the ``lbfgs`` experiment."""

from __future__ import annotations

from pathlib import Path

from lorenzderby.plotting import ranking
from lorenzderby.plotting.style import INK, MUTED, use_style
from lorenzderby.problems import get_problem


def make_figure(settings, results: dict, target: float = 1.0) -> Path:
    """Rank every method tested so far by its cost to reach a target.

    One panel per problem. The rows of the earlier experiments are read from
    their stored results; the L-BFGS rows are shaded.

    Args:
        settings: Settings of the ``lbfgs`` experiment.
        results: Its results.
        target: Target RMSE of the ranking.

    Returns:
        The path of the figure, ``lbfgs.png`` in the results directory.
    """
    from lorenzderby.experiments import lbfgs as exp

    plt = use_style()
    S = settings
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.9))
    fig.subplots_adjust(left=0.205, right=0.955, top=0.82, bottom=0.08, wspace=0.98)
    for ax, prob in zip(axes, S.problems, strict=True):
        rows = ranking.earlier_rows(S.results_dir, prob, target, before="lbfgs")
        rows += [
            (label, d, INK, True)
            for label, d, _ in exp.ranking_rows(S, results, prob, target, short=False)
        ]
        ranking.draw(ax, rows, S.reliable, target, label_size=9.5)
        ax.set_title(get_problem(prob).label, fontsize=11, fontweight="bold", loc="left", pad=18)
    fig.suptitle(
        f"Every method tested, ranked by cost to reach RMSE {target:g}: "
        "Gjini et al. (2026) Lorenz-96 problems",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.945,
        f"{S.n_experiments} experiments each, every method at its tuned "
        "setting. Marker: "
        "mean; bar: 5th–95th percentile; experiments that miss the target count their full "
        "cost. L-BFGS rows are shaded.\nFilled marker: reaches the target in at least "
        f"{100 * S.reliable:.0f}% of experiments (above the dashed line); open: fewer. "
        "Ensemble and plain SGD-style counts exclude one RMSE-check run per iteration, "
        "as in the paper.",
        ha="center",
        va="top",
        fontsize=8.5,
        color=MUTED,
        linespacing=1.4,
    )
    path = S.results_dir / "lbfgs.png"
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"Figure written to {path}")
    return path
