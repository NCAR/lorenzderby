"""SGD preconditioned with a frozen Gauss-Newton Hessian.

Setup, common to all variants: start from one prior draw (as
Levenberg-Marquardt and the SGD-style optimizers do), run the model once
there, and estimate the Jacobian ``J`` of the whitened residual ``r(v) =
[R^-1/2 (G(phi(v)) - y); v]`` by forward differences with a wide step ``h_J``
in each coordinate (``n`` runs for ``n`` unknowns). The Gauss-Newton Hessian
of the loss ``L = 0.5 |r|^2`` is ``H = J^T J``. Both ``J`` and ``H`` are then
frozen. Each iteration takes the step ``v <- v - lr * H^-1 * g``, and the
variants differ only in where the stochastic gradient ``g`` comes from:

``"jacobian"``
    ``g = J^T r(v)``: one fresh noisy model run per iteration, mapped back
    through the frozen Jacobian. Uses all the statistics the model returns.
    (Gauss-Newton with a frozen Jacobian and a damped step.)

``"random"``
    ``g`` from central differences of the scalar loss along ``k`` random sign
    vectors, as in :mod:`lorenzderby.experiments.fig6` (``2 k`` runs per
    iteration); only the step is preconditioned.

``"whitened"``
    The same, but in coordinates ``w = H^1/2 v``: the random directions are
    ``H^-1/2 d``, so the perturbations as well as the step follow the Hessian
    (``2 k`` runs per iteration).

With one unknown ``H`` is a number, so ``"random"`` and ``"whitened"`` are
both ordinary finite-difference gradient descent with the learning rate set
by the Hessian.

Cost and stopping: every forward run is counted, including the Jacobian and
the one run per iteration at the current estimate, which also gives its RMSE
(Eq. 36). An experiment stops at the first estimate whose RMSE is below the
target, or at the iteration cap.

Results are kept in one group per problem, with keys ``(variant,
jacobian_step, step, learning_rate, directions, seed)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from lorenzderby.config import MultiProblemSettings
from lorenzderby.experiments import common
from lorenzderby.gradients.finite_difference import random_direction_gradient
from lorenzderby.plotting.style import INK
from lorenzderby.problems import CountedResidual, get_problem
from lorenzderby.tables import print_rows, write_csv
from lorenzderby.tuning import TargetLog, pick_best

NAME = "precond_sgd"
KEY_FIELDS = {
    p: ("variant", "jacobian_step", "step", "learning_rate", "directions", "seed")
    for p in ("const", "grid")
}
CHUNKSIZE = 4
VARIANTS = ("jacobian", "whitened", "random")
LABELS = {
    "jacobian": "Precond. SGD, Jacobian gradient",
    "whitened": "Precond. SGD, whitened random directions",
    "random": "Precond. SGD, random directions",
}
#: Marker and marker size of each variant in the figures.
MARKERS = {"jacobian": ("*", 150), "whitened": ("^", 62), "random": ("v", 62)}

jobs = common.jobs
job_done = common.job_done


@dataclass(frozen=True)
class Settings(MultiProblemSettings):
    """Settings of the preconditioned-SGD experiment.

    Attributes:
        configs: For each problem, the settings tried: ``(variant,
            jacobian_step, step, learning_rate, directions)``. ``step`` is the
            finite-difference step of the random-direction gradients, ``None``
            for the ``"jacobian"`` variant.
        v_bound: A run counts as diverged once a whitened unknown exceeds this
            in absolute value.
    """

    configs: dict[str, tuple[tuple, ...]]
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
            ("variant", "jacobian_step", "step", "learning_rate", "directions"),
            (str, float, common.optional(float), float, int),
        )
        return cls(**cls.common(raw), configs=configs, v_bound=float(raw["v_bound"]))

    def jacobian_steps(self, prob: str) -> tuple[float, ...]:
        """Return the Jacobian steps tried for the ``"jacobian"`` variant.

        Args:
            prob: Name of the problem.

        Returns:
            The steps, in the order of the settings.
        """
        return tuple(dict.fromkeys(c[1] for c in self.configs[prob] if c[0] == "jacobian"))


def run_job(settings: Settings, job: tuple) -> list:
    """Run preconditioned SGD once.

    Args:
        settings: The experiment's settings.
        job: ``(problem, variant, jacobian_step, step, learning_rate,
            directions, seed)``.

    Returns:
        One ``(problem, key, record)``. The record holds when each target was
        met and the estimate then, all runs made, whether the run diverged,
        the RMSE of every estimate with the runs spent by then, and the final
        estimate.
    """
    prob, variant, h_j, h, lr, k, seed = job
    P = get_problem(prob)
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=P.n)  # same start as LM and SGD
    c = CountedResidual(P)
    sq2 = np.sqrt(2)  # the authors' r carries 1/sqrt(2)
    log, diverged = TargetLog(settings.targets, P.n), False
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sq2 * c.residual(v)
        J = sq2 * c.jac(v, "forward", h_j)
        H = J.T @ J
        if np.all(np.isfinite(H)):
            w, Q = np.linalg.eigh(H)
            H_inv = (Q / w) @ Q.T
            H_inv_sqrt = (Q / np.sqrt(w)) @ Q.T
        else:
            diverged = True
        for _ in range(settings.max_iterations[prob]):
            if diverged:
                break
            log.update(c.trace[-1][1], c.runs, P.to_phi(v))
            if log.done:
                break
            if variant == "jacobian":
                step = H_inv @ (J.T @ r)
            elif variant == "whitened":
                step = H_inv_sqrt @ random_direction_gradient(c.loss, v, h, k, transform=H_inv_sqrt)
            else:
                step = H_inv @ random_direction_gradient(c.loss, v, h, k)
            v = v - lr * step
            if not np.all(np.isfinite(v)) or np.abs(v).max() > settings.v_bound:
                diverged = True
                break
            r = sq2 * c.residual(v)
    rec = dict(
        hit_runs=log.runs,
        hit_phi=log.phi,
        total_runs=c.runs,
        diverged=diverged,
        rmse=np.array([t[1] for t in c.trace]),
        runs_at=np.array([t[0] for t in c.trace]),
        phi_end=np.full(P.n, np.nan) if diverged else P.to_phi(v),
    )
    return [(prob, (variant, h_j, h, lr, k, seed), rec)]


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
        forcing error ``"err"`` and ``"diverged"``.
    """
    return common.summarise(settings, results, prob, cfg, target, extra=("diverged",))


def best(
    settings: Settings,
    results: dict,
    prob: str,
    variant: str,
    target: float,
    h_j: float | None = None,
) -> dict:
    """Return the summary of a variant at its tuned setting.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        variant: Name of the variant.
        target: Target RMSE.
        h_j: If given, only settings with this Jacobian step are considered.

    Returns:
        The summary of the setting the tuning rule prefers.
    """
    cands = [
        summarise(settings, results, prob, cfg, target)
        for cfg in settings.configs[prob]
        if cfg[0] == variant and (h_j is None or cfg[1] == h_j)
    ]
    return pick_best(cands, settings.reliable)


def ranking_rows(settings: Settings, results: dict, prob: str, target: float) -> list[tuple]:
    """Return this experiment's rows for a ranking of methods.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        target: Target RMSE.

    Returns:
        ``(label, summary, colour)`` for each variant at its tuned setting.
    """
    return [(LABELS[v], best(settings, results, prob, v, target), INK) for v in VARIANTS]


def setting_label(cfg: tuple) -> str:
    """Describe a setting in a table cell.

    Args:
        cfg: The setting.

    Returns:
        A short label such as ``"hJ=8 lr=0.5"``.
    """
    _, h_j, h, lr, k = cfg
    return f"hJ={h_j:g} lr={lr:g}" + ("" if h is None else f" h={h:g} k={k}")


def write_tables(settings: Settings, results: dict) -> None:
    """Write the summary table and the table of every setting; print the first.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S = settings
    head = (
        "problem",
        "variant",
        "target_rmse",
        "tuned_setting",
        "success_pct",
        "mean_runs",
        "p05_runs",
        "p95_runs",
        "diverged_pct",
        "median_rms_err",
    )
    rows, full = [head], [head]

    def row(prob, variant, t, d):
        """Format the row of one setting."""
        return (
            prob,
            variant,
            t,
            setting_label(d["cfg"]),
            *common.run_stats(d),
            f"{100 * d['diverged'].mean():.0f}",
            f"{np.nanmedian(d['err']):.2f}",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for prob in S.problems:
            for variant in VARIANTS:
                for t in S.targets:
                    rows.append(row(prob, variant, t, best(S, results, prob, variant, t)))
                    full += [
                        row(prob, variant, t, summarise(S, results, prob, cfg, t))
                        for cfg in S.configs[prob]
                        if cfg[0] == variant
                    ]
    write_csv(S.results_dir / "precond_sgd_summary.csv", rows)
    path = write_csv(S.results_dir / "precond_sgd_all_settings.csv", full)
    print_rows(rows)
    print(f"(every setting: {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import precond_sgd as plot

    return plot.make_figure(settings, results)
