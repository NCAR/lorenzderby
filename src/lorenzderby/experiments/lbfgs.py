"""L-BFGS, with and without a line search.

L-BFGS builds a curvature model from differences of successive gradients, so
it is sensitive to gradient noise in a way SGD is not. Two implementations are
tried, each with the gradient estimators of the earlier experiments.

Implementations:

``"scipy"``
    ``scipy.optimize.minimize(method="L-BFGS-B")``: the standard algorithm
    with its Wolfe line search. Every line-search trial needs the loss and the
    gradient.

``"fixed"``
    :func:`lorenzderby.optimizers.lbfgs_fixed`: a fixed step length and no
    line search, as ``torch.optim.LBFGS`` does by default.

Gradients of ``L(v) = 0.5 |R^-1/2 (G - y)|^2 + 0.5 |v|^2``:

``"fd"``
    Central differences of the scalar loss in every coordinate with step ``h``
    (``2 n`` runs for ``n`` unknowns).

``"random"``
    Central differences along ``k`` random sign vectors, as in
    :mod:`lorenzderby.experiments.fig6` (``2 k`` runs; 40 unknowns only).

``"jacobian"``
    ``g = J^T r(v)`` with the Jacobian ``J`` of the residual estimated once at
    the start by forward differences with a wide step ``h`` (``n`` runs) and
    then frozen, as in :mod:`lorenzderby.experiments.precond_sgd` (one run per
    gradient).

Start: one prior draw. Every forward run is counted. One run at each iterate
(each line-search trial for ``"scipy"``) gives the loss and the RMSE (Eq. 36);
the cost to reach a target is the number of runs spent up to the first such
point whose RMSE is below it. An experiment ends at the iteration cap or, for
40 unknowns, at a cap on the runs: the largest budget the SGD-style optimizers
had.

Results are kept in one group per problem, with keys ``(implementation,
gradient, step, learning_rate, directions, seed)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from lorenzderby.config import MultiProblemSettings
from lorenzderby.experiments import common
from lorenzderby.gradients.finite_difference import coordinate_gradient, random_direction_gradient
from lorenzderby.optimizers import Done, lbfgs_fixed
from lorenzderby.plotting.style import INK
from lorenzderby.problems import CountedResidual, get_problem
from lorenzderby.tables import print_rows, write_csv
from lorenzderby.tuning import hits_from_trace, pick_best

NAME = "lbfgs"
KEY_FIELDS = {
    p: ("implementation", "gradient", "step", "learning_rate", "directions", "seed")
    for p in ("const", "grid")
}
CHUNKSIZE = 2
VARIANTS = tuple((i, g) for i in ("scipy", "fixed") for g in ("fd", "random", "jacobian"))
IMPL = {"scipy": "L-BFGS-B (line search)", "fixed": "L-BFGS (fixed step)"}
GRAD = {"fd": "FD gradient", "random": "random-dir. gradient", "jacobian": "Jacobian gradient"}

jobs = common.jobs
job_done = common.job_done


@dataclass(frozen=True)
class Settings(MultiProblemSettings):
    """Settings of the L-BFGS experiment.

    Attributes:
        configs: For each problem, the settings tried: ``(implementation,
            gradient, step, learning_rate, directions)``. ``learning_rate`` is
            ``None`` for the line-search implementation.
        history: Number of curvature pairs kept.
        run_cap: For each problem, a cap on the forward runs of one
            experiment, or ``None``.
        v_bound: A run counts as diverged once a whitened unknown exceeds this
            in absolute value.
    """

    configs: dict[str, tuple[tuple, ...]]
    history: int
    run_cap: dict[str, int | None]
    v_bound: float

    @classmethod
    def from_dict(cls, raw: dict) -> Settings:
        """Build the settings from the mapping read from YAML.

        Args:
            raw: The YAML mapping.

        Returns:
            The settings.
        """
        configs = common.read_configs(
            raw["settings"],
            ("implementation", "gradient", "step", "learning_rate", "directions"),
            (str, str, float, common.optional(float), int),
        )
        return cls(
            **cls.common(raw),
            configs=configs,
            history=int(raw["history"]),
            run_cap={p: common.optional(int)(c) for p, c in raw["run_cap"].items()},
            v_bound=float(raw["v_bound"]),
        )


def run_job(settings: Settings, job: tuple) -> list:
    """Run L-BFGS once.

    Args:
        settings: The experiment's settings.
        job: ``(problem, implementation, gradient, step, learning_rate,
            directions, seed)``.

    Returns:
        One ``(problem, key, record)``. The record holds when each target was
        met and the estimate then, all runs made, how the run ended, the RMSE
        of every iterate with the runs spent by then, and the last iterate.
    """
    prob, impl, grad, h, lr, k, seed = job
    S, P = settings, get_problem(prob)
    np.random.seed(seed)
    v0 = np.random.normal(0, 1, size=P.n)
    c = CountedResidual(P)
    sq2 = np.sqrt(2)
    cap = S.run_cap[prob] if S.run_cap[prob] is not None else np.inf
    max_iter, strictest = S.max_iterations[prob], min(S.targets)
    J = None

    def loss_grad(v):
        """Return the loss and a gradient estimate; stop at the target or the cap."""
        nonlocal J
        if c.runs >= cap or (c.trace and c.trace[-1][1] < strictest):
            raise Done("budget" if c.runs >= cap else "target")
        r = sq2 * c.residual(v)  # one run: loss and RMSE of this point
        if grad == "jacobian":
            if J is None:
                J = sq2 * c.jac(v, "forward", h)  # n runs, once
            g = J.T @ r
        elif grad == "fd":
            g = coordinate_gradient(c.loss, v, h)
        else:
            g = random_direction_gradient(c.loss, v, h, k)
        return 0.5 * r @ r, g

    end = "finished"
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if impl == "scipy":
                sol = minimize(
                    loss_grad,
                    v0,
                    jac=True,
                    method="L-BFGS-B",
                    options=dict(maxiter=max_iter, maxfun=10**7, maxcor=S.history),
                )
                end = "solver stopped" if sol.nit < max_iter else "iteration cap"
            else:
                lbfgs_fixed(loss_grad, v0, lr, max_iter, history=S.history, v_bound=S.v_bound)
                end = "iteration cap"
        except Done as e:
            end = str(e)
    runs = np.array([t[0] for t in c.trace])
    rmse = np.array([t[1] for t in c.trace])
    hit_runs, hit_phi = hits_from_trace(
        S.targets, runs, rmse, lambda i: P.to_phi(c.trace[i][2]), P.n
    )
    rec = dict(
        hit_runs=hit_runs,
        hit_phi=hit_phi,
        total_runs=c.runs,
        end=end,
        rmse=rmse,
        runs_at=runs,
        phi_end=P.to_phi(c.trace[-1][2]),
    )
    return [(prob, (impl, grad, h, lr, k, seed), rec)]


def summarise(settings: Settings, results: dict, prob: str, cfg: tuple, target: float) -> dict:
    """Summarise the experiments of one setting for one target.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        cfg: The setting.
        target: Target RMSE.

    Returns:
        The setting ``"cfg"`` and, per experiment, ``"ok"``, ``"runs"``, the
        forcing error ``"err"`` and the median RMSE of the last three iterates
        ``"final"``; also ``"ends"``, the number of experiments that ended in
        each way.
    """
    out = common.summarise(settings, results, prob, cfg, target)
    recs = [results[prob][(*cfg, s)] for s in settings.seeds]
    ends = [str(r["end"]) for r in recs]
    out.update(
        final=np.array([np.median(r["rmse"][-3:]) for r in recs]),
        ends={e: ends.count(e) for e in sorted(set(ends))},
    )
    return out


def best(
    settings: Settings, results: dict, prob: str, impl: str, grad: str, target: float
) -> dict | None:
    """Return the summary of a variant at its tuned setting.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        impl: Implementation.
        grad: Gradient estimator.
        target: Target RMSE.

    Returns:
        The summary of the setting the tuning rule prefers, or ``None`` if the
        variant was not run on that problem.
    """
    cands = [
        summarise(settings, results, prob, cfg, target)
        for cfg in settings.configs[prob]
        if cfg[0] == impl and cfg[1] == grad
    ]
    return pick_best(cands, settings.reliable)


def ranking_rows(
    settings: Settings, results: dict, prob: str, target: float, short: bool = True
) -> list[tuple]:
    """Return this experiment's rows for a ranking of methods.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        target: Target RMSE.
        short: Abbreviate the label of the random-direction gradient.

    Returns:
        ``(label, summary, colour)`` for each variant run on the problem.
    """
    rows = []
    for impl, grad in VARIANTS:
        d = best(settings, results, prob, impl, grad, target)
        if d is not None:
            kind = "random dirs." if short and grad == "random" else GRAD[grad]
            rows.append((f"{IMPL[impl]}, {kind}", d, INK))
    return rows


def setting_label(cfg: tuple) -> str:
    """Describe a setting in a table cell.

    Args:
        cfg: The setting.

    Returns:
        A short label such as ``"h=0.3 k=20 lr=0.5"``.
    """
    _, grad, h, lr, k = cfg
    return (
        f"h={h:g}" + (f" k={k}" if grad == "random" else "") + ("" if lr is None else f" lr={lr:g}")
    )


def write_tables(settings: Settings, results: dict) -> None:
    """Write the summary table and the table of every setting; print the first.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S = settings
    head = (
        "problem",
        "implementation",
        "gradient",
        "target_rmse",
        "tuned_setting",
        "success_pct",
        "mean_runs",
        "p05_runs",
        "p95_runs",
        "median_final_rmse",
        "median_rms_err",
        "how_runs_ended",
    )

    def row(prob, d, t):
        """Format the row of one setting."""
        return (
            prob,
            d["cfg"][0],
            d["cfg"][1],
            t,
            setting_label(d["cfg"]),
            *common.run_stats(d),
            f"{np.nanmedian(d['final']):.2f}",
            f"{np.nanmedian(d['err']):.2f}",
            "; ".join(f"{k} {v}" for k, v in d["ends"].items()),
        )

    rows, full = [head], [head]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for prob in S.problems:
            for impl, grad in VARIANTS:
                for t in S.targets:
                    d = best(S, results, prob, impl, grad, t)
                    if d is not None:
                        rows.append(row(prob, d, t))
            for cfg in S.configs[prob]:
                full += [row(prob, summarise(S, results, prob, cfg, t), t) for t in S.targets]
    write_csv(S.results_dir / "lbfgs_summary.csv", rows)
    path = write_csv(S.results_dir / "lbfgs_all_settings.csv", full)
    print_rows(rows, keep=lambda r: r[3] in ("target_rmse", 1.0, 1.2))
    print(f"(every setting: {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import lbfgs as plot

    return plot.make_figure(settings, results)
