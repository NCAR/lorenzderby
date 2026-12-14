"""Levenberg-Marquardt with a wide finite-difference Jacobian step.

In the paper Levenberg-Marquardt (SciPy's ``least_squares`` with
``method="lm"`` and its default step) stops at its starting guess: a step of
about 1e-8 differentiates the chaotic noise of the forward model, not the
large-scale shape of the loss. Here the same solver and the authors' residual
function are used, with the Jacobian step widened:

``"relative"``
    The solver's own ``diff_step`` argument. For ``method="lm"`` the step for
    coordinate ``j`` is ``diff_step * |x_j|``, so it is narrow wherever
    ``x_j`` is small. A step of ``null`` is the solver's default and
    reproduces the paper's baseline.

``"forward"``, ``"central"``
    A Jacobian supplied to the solver, built from forward or central
    differences with the same absolute step in every whitened coordinate.
    Costs ``n`` or ``2 n`` forward runs per Jacobian for ``n`` unknowns.

Start: one prior draw, as in the paper. Every forward run the solver makes is
counted (residual and Jacobian evaluations). Each residual evaluation at a
trial point also gives that point's RMSE (Eq. 36), so the cost to reach a
target is the number of runs spent up to the first trial point whose RMSE is
below it; no extra check runs are needed.

Results are kept in one group per problem, with keys ``(jacobian, step,
seed)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from lorenzderby.config import MultiProblemSettings, expand_grid, number
from lorenzderby.plotting.style import COLORS
from lorenzderby.problems import CountedResidual, get_problem
from lorenzderby.tables import print_rows, write_csv
from lorenzderby.tuning import hits_from_trace, pick_best, summarise_hits

NAME = "lm_wide_step"
KEY_FIELDS = {p: ("jacobian", "step", "seed") for p in ("const", "grid")}
CHUNKSIZE = 4


@dataclass(frozen=True)
class Settings(MultiProblemSettings):
    """Settings of the wide-step Levenberg-Marquardt experiment.

    Attributes:
        configs: The ``(jacobian, step)`` settings tried.
    """

    configs: tuple[tuple, ...]

    @classmethod
    def from_dict(cls, raw: dict) -> Settings:
        """Build the settings from the mapping read from YAML.

        Args:
            raw: The YAML mapping.

        Returns:
            The settings.
        """
        configs = tuple(
            (mode, None if h is None else float(number(h)))
            for mode, h in expand_grid(raw["jacobians"], ("mode", "step"))
        )
        return cls(**cls.common(raw), configs=configs)

    @property
    def forward_steps(self) -> tuple[float, ...]:
        """Steps tried for the forward-difference Jacobian."""
        return tuple(h for mode, h in self.configs if mode == "forward")


def run_job(settings: Settings, job: tuple) -> list:
    """Run Levenberg-Marquardt once.

    Args:
        settings: The experiment's settings.
        job: ``(problem, jacobian, step, seed)``.

    Returns:
        One ``(problem, key, record)``. The record holds the runs made, when
        each target was met and the estimate then, the RMSE and estimate at
        the end, and how far the solver moved from its start relative to the
        start's norm.
    """
    prob, mode, h, seed = job
    P = get_problem(prob)
    np.random.seed(seed)
    v0 = np.random.normal(0, 1, size=P.n)  # same start as the paper's LM runs
    c = CountedResidual(P)
    kw = dict(method="lm", xtol=1e-8, ftol=1e-8, max_nfev=settings.max_iterations[prob])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if mode == "relative":
                # The solver differences internally; count its Jacobian runs via nfev.
                sol = least_squares(c.residual, v0, diff_step=h, **kw)
            else:
                sol = least_squares(c.residual, v0, jac=lambda v: c.jac(v, mode, h), **kw)
            v_end = sol.x
        except (ValueError, np.linalg.LinAlgError):
            v_end = np.full(P.n, np.nan)
    runs = np.array([t[0] for t in c.trace])
    rm = np.array([t[1] for t in c.trace])
    total_runs = c.runs
    if mode == "relative":
        # Trial points and Jacobian perturbations share one call log here; only
        # the solver's final point is a clean estimate, so check it directly.
        fin = np.isfinite(v_end).all()
        final_rmse = (
            np.sqrt(2) * np.linalg.norm(c.raw(v_end)[: P.n_y]) / np.sqrt(P.n_y) if fin else np.nan
        )
        hit_runs = np.full(len(settings.targets), np.nan)
        hit_phi = np.full((len(settings.targets), P.n), np.nan)
        for i, t in enumerate(settings.targets):
            if fin and final_rmse < t:
                hit_runs[i], hit_phi[i] = c.runs, P.to_phi(v_end)
    else:
        hit_runs, hit_phi = hits_from_trace(
            settings.targets, runs, rm, lambda i: P.to_phi(c.trace[i][2]), P.n
        )
        final_rmse = rm[-1] if len(rm) else np.nan
    rec = dict(
        total_runs=total_runs,
        hit_runs=hit_runs,
        hit_phi=hit_phi,
        final_rmse=float(final_rmse),
        phi_end=P.to_phi(v_end),
        moved=float(np.linalg.norm(v_end - v0) / np.linalg.norm(v0)),
    )
    return [(prob, (mode, h, seed), rec)]


def jobs(settings: Settings) -> list[tuple]:
    """List every optimizer run of the experiment.

    Args:
        settings: The experiment's settings.

    Returns:
        The jobs ``(problem, jacobian, step, seed)``.
    """
    return [
        (p, m, h, s) for p in settings.problems for m, h in settings.configs for s in settings.seeds
    ]


def job_done(settings: Settings, job: tuple, results: dict) -> bool:
    """Tell whether the record of a job is already stored.

    Args:
        settings: The experiment's settings.
        job: The job.
        results: The results collected so far.

    Returns:
        ``True`` if the job need not be run.
    """
    return tuple(job[1:]) in results[job[0]]


def summarise(settings: Settings, results: dict, prob: str, mode: str, h, target: float) -> dict:
    """Summarise the experiments of one setting for one target.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        mode: Kind of Jacobian.
        h: Its step.
        target: Target RMSE.

    Returns:
        Per experiment: ``"ok"``, ``"runs"``, the forcing error ``"err"``,
        ``"final_rmse"`` and ``"moved"``.
    """
    recs = [results[prob][(mode, h, s)] for s in settings.seeds]
    out = summarise_hits(recs, settings.target_index(target), get_problem(prob).truth)
    out.update(
        final_rmse=np.array([r["final_rmse"] for r in recs]),
        moved=np.array([r["moved"] for r in recs]),
    )
    return out


def best_forward(settings: Settings, results: dict, prob: str, target: float) -> tuple[float, dict]:
    """Choose the step of the forward-difference Jacobian by the tuning rule.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        target: Target RMSE.

    Returns:
        The chosen step and its summary.
    """
    cands = [
        dict(summarise(settings, results, prob, "forward", h, target), h=h)
        for h in settings.forward_steps
    ]
    best = pick_best(cands, settings.reliable)
    return best["h"], best


def ranking_rows(settings: Settings, results: dict, prob: str, target: float) -> list[tuple]:
    """Return this experiment's row for a ranking of methods.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        target: Target RMSE.

    Returns:
        ``(label, summary, colour)`` for Levenberg-Marquardt at its tuned step.
    """
    return [("LM, wide step", best_forward(settings, results, prob, target)[1], COLORS["LM"])]


def write_tables(settings: Settings, results: dict) -> None:
    """Write ``lm_wide_step.csv`` and print the rows for RMSE 1 and 1.2.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S = settings
    rows = [
        (
            "problem",
            "jacobian",
            "step",
            "target_rmse",
            "success_pct",
            "mean_runs",
            "p05_runs",
            "p95_runs",
            "mean_runs_when_reached",
            "median_final_rmse",
            "median_rms_err",
        )
    ]
    for prob in S.problems:
        for mode, h in S.configs:
            for t in S.targets:
                d = summarise(S, results, prob, mode, h, t)
                rows.append(
                    (
                        prob,
                        mode,
                        "default" if h is None else f"{h:g}",
                        t,
                        f"{100 * d['ok'].mean():.0f}",
                        f"{d['runs'].mean():.0f}",
                        f"{np.percentile(d['runs'], 5):.0f}",
                        f"{np.percentile(d['runs'], 95):.0f}",
                        f"{d['runs'][d['ok']].mean():.0f}" if d["ok"].any() else "-",
                        f"{np.nanmedian(d['final_rmse']):.2f}",
                        f"{np.nanmedian(d['err']):.2f}",
                    )
                )
    path = write_csv(S.results_dir / "lm_wide_step.csv", rows)
    print_rows(rows, keep=lambda r: r[3] in ("target_rmse", 1.0, 1.2))
    print(f"(all targets: {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import lm_wide_step as plot

    return plot.make_figure(settings, results)
