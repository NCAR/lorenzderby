"""Optimizers driven by least-squares shadowing gradients.

The ordinary tangent or adjoint ("backpropagation") gradient of a long-time
statistic of a chaotic model grows exponentially with the averaging time and
is useless (see :mod:`lorenzderby.experiments.fig5` and
:mod:`lorenzderby.experiments.fig6`). Least-squares shadowing (LSS; Wang, Hu
and Blonigan, 2014), implemented in :mod:`lorenzderby.gradients.shadowing`,
gives a usable gradient from a single trajectory.

LSS assumes the flow is chaotic everywhere (uniformly hyperbolic). Where part
of the grid is forced too weakly to be chaotic the shadowing direction is not
well defined and the gradient is unreliable; :func:`verify` tests such a
point.

Every iteration runs the model once at the current estimate. That run gives
the statistics, hence the RMSE (Eq. 36), and its trajectory after spin-up is
the one LSS is applied to. So forward runs equal iterations, but each LSS
solve also costs computing time, which is measured and reported in units of
forward runs.

Optimizers driven by the LSS gradient:

``"SGD"``, ``"SGD+mom"``, ``"Adam"``, ``"AdamW"``
    The update rules of :class:`lorenzderby.optimizers.Optimizer`.

``"GN"``
    Damped Gauss-Newton, ``v <- v - lr (J^T J + I)^-1 (J^T r + v)``, with a
    fresh LSS Jacobian every iteration.

``"GN-frozen"``
    The same with the LSS Jacobian of the first run kept throughout (the
    preconditioned SGD of :mod:`lorenzderby.experiments.precond_sgd` with LSS
    in place of finite differences).

Start: one prior draw.

Results are kept in one group per problem, with keys ``(method,
learning_rate, seed)``. The verification of the gradients, which also holds
the timing, is kept in ``shadowing_check.json``.
"""

from __future__ import annotations

import json
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from lorenzderby.config import MultiProblemSettings
from lorenzderby.experiments import common
from lorenzderby.gradients import adjoint
from lorenzderby.gradients.finite_difference import random_direction_gradient
from lorenzderby.gradients.shadowing import LSS, run_model
from lorenzderby.optimizers import FIRST_ORDER_METHODS, Optimizer
from lorenzderby.plotting.style import INK
from lorenzderby.problems import get_problem
from lorenzderby.tables import print_rows, write_csv
from lorenzderby.tuning import TargetLog, pick_best

NAME = "shadowing"
KEY_FIELDS = {p: ("method", "learning_rate", "seed") for p in ("const", "grid")}
CHUNKSIZE = 2
METHODS = (*FIRST_ORDER_METHODS, "GN", "GN-frozen")
LABELS = {
    **{m: f"{m}, LSS gradient" for m in FIRST_ORDER_METHODS},
    "GN": "Gauss-Newton, LSS Jacobian",
    "GN-frozen": "Precond. SGD, LSS Jacobian",
}

jobs = common.jobs
job_done = common.job_done


@dataclass(frozen=True)
class Settings(MultiProblemSettings):
    """Settings of the shadowing experiment.

    Attributes:
        configs: For each problem, the settings tried: ``(method,
            learning_rate)``.
        weight_decay: Weight decay of AdamW for each problem.
        v_bound: A run counts as diverged once a whitened unknown exceeds this
            in absolute value.
        check: Settings of :func:`verify`.
    """

    configs: dict[str, tuple[tuple, ...]]
    weight_decay: dict[str, float]
    v_bound: float
    check: dict

    @classmethod
    def from_dict(cls, raw: dict) -> Settings:
        """Build the settings from the mapping read from YAML.

        Args:
            raw: The YAML mapping.

        Returns:
            The settings.
        """
        configs = {
            p: tuple((m, float(lr)) for m in METHODS for lr in rates[m])
            for p, rates in raw["learning_rates"].items()
        }
        return cls(
            **cls.common(raw),
            configs=configs,
            weight_decay={p: float(w) for p, w in raw["adamw_decay"].items()},
            v_bound=float(raw["v_bound"]),
            check=dict(raw["check"]),
        )

    @property
    def check_path(self) -> Path:
        """File holding the verification of the gradients and the timing."""
        return self.results_dir / "shadowing_check.json"


# --------------------------------------------------------------------------
# Verification and timing
# --------------------------------------------------------------------------
def verify(settings: Settings) -> dict:
    """Verify the LSS gradients on the 40-unknown problem and time the solves.

    Three checks: that the adjoint gradient agrees with the tangent Jacobian;
    how the direction of the LSS gradient of the misfit compares with a
    reference built from averaged finite differences, next to other
    single-shot estimates, at four points; and how long the LSS solves take
    relative to a forward run, for both problems.

    Args:
        settings: The experiment's settings.

    Returns:
        A dictionary with ``"adjoint_vs_tangent"`` (largest difference),
        ``"timing"`` (per problem: ``"run_ms"`` and the cost of the
        ``"adjoint"`` and ``"tangent"`` solves in forward runs) and
        ``"points"`` (per point: its ``"name"``, the norm of the reference
        gradient ``"ref_norm"``, and for each estimator the cosines with the
        reference ``"cos"`` and the relative length ``"norm"``).
    """
    C = settings.check
    pairs, n_est, k = int(C["reference_pairs"]), int(C["estimates"]), int(C["directions"])
    h_ref, h_dir, h_wide = (float(C[x]) for x in ("reference_step", "direction_step", "wide_step"))
    out = dict(points=[], timing={})
    np.random.seed(0)
    P = get_problem("grid")
    n, b_par = P.n, P.forcing_jacobian
    v = np.random.normal(0, 1, n)
    W, s = run_model(P, v)
    lss = LSS(W, P.dt)
    a = np.random.normal(size=2 * n)
    out["adjoint_vs_tangent"] = float(
        np.abs(lss.gradient(a, b_par) - lss.jacobian(b_par).T @ a).max()
    )
    for prob in settings.problems:
        Q = get_problem(prob)
        x = np.zeros(Q.n)
        W, s = run_model(Q, x)
        t = [time.perf_counter()]
        for _ in range(30):
            run_model(Q, x)
        t.append(time.perf_counter())
        for _ in range(3):
            LSS(W, Q.dt).gradient(np.ones(Q.n_y), Q.forcing_jacobian)
        t.append(time.perf_counter())
        for _ in range(3):
            LSS(W, Q.dt).jacobian(Q.forcing_jacobian)
        t.append(time.perf_counter())
        run = (t[1] - t[0]) / 30
        out["timing"][prob] = dict(
            run_ms=1e3 * run, adjoint=(t[2] - t[1]) / 3 / run, tangent=(t[3] - t[2]) / 3 / run
        )

    def cos(x, y):
        """Return the cosine of the angle between two vectors."""
        return float(x @ y / np.linalg.norm(x) / np.linalg.norm(y))

    v_true = P.to_v(P.truth)
    v_prior = np.random.normal(0, 1, n)
    # last point: forcing 8 + 10 sin(4 pi l / 40), below zero on part of the grid,
    # where the flow is no longer chaotic
    v_mixed = P.to_v(8 + 10 * np.sin(4 * np.pi * np.arange(n) / n))
    points = (
        ("a prior draw", v_prior),
        ("halfway to the truth", 0.5 * (v_prior + v_true)),
        ("near the truth", v_true + 0.3 * np.random.normal(0, 1, n)),
        ("forcing < 0 on part of the grid", v_mixed),
    )
    kinds = (
        "LSS (1 run)",
        "ordinary adjoint (1 run)",
        f"random directions, k={k} ({2 * k} runs)",
        f"wide finite differences ({n + 1} runs)",
    )
    for name, v in points:
        # reference: central differences of statistics averaged over many pairs
        J = np.zeros((P.n_y, n))
        for j in range(n):
            e = np.zeros(n)
            e[j] = h_ref
            J[:, j] = np.mean(
                [run_model(P, v + e)[1] - run_model(P, v - e)[1] for _ in range(pairs)], 0
            )
        g_ref = J.T @ np.mean([run_model(P, v)[1] for _ in range(pairs)], 0)
        est = {kind: [] for kind in kinds}
        for _ in range(n_est):
            W, s = run_model(P, v)
            est[kinds[0]].append(LSS(W, P.dt).gradient(P.r_sqrt_inv.T @ s, b_par))
            with np.errstate(all="ignore"):
                est[kinds[1]].append(adjoint.misfit_gradient(P, v))
            est[kinds[2]].append(random_direction_gradient(P.misfit, v, h_dir, k))
            s0 = run_model(P, v)[1]
            Jw = np.array(
                [(run_model(P, v + h_wide * np.eye(n)[j])[1] - s0) / h_wide for j in range(n)]
            ).T
            est[kinds[3]].append(Jw.T @ s)
        out["points"].append(
            dict(
                name=name,
                ref_norm=float(np.linalg.norm(g_ref)),
                cos={kind: [cos(g, g_ref) for g in gs] for kind, gs in est.items()},
                norm={
                    kind: float(np.median([np.linalg.norm(g) for g in gs]) / np.linalg.norm(g_ref))
                    for kind, gs in est.items()
                },
            )
        )
    return out


def prepare(settings: Settings) -> None:
    """Verify and time the LSS gradients, unless that has been done.

    Args:
        settings: The experiment's settings.
    """
    if not settings.check_path.exists():
        print("Verifying and timing least-squares shadowing ...", flush=True)
        check = verify(settings)
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        settings.check_path.write_text(json.dumps(check, indent=1) + "\n")
        _read_check.cache_clear()


@lru_cache(maxsize=4)
def _read_check(path: Path) -> dict:
    """Read a verification file.

    Args:
        path: The file.

    Returns:
        Its content.
    """
    return json.loads(path.read_text())


def load_check(settings: Settings) -> dict:
    """Read the stored verification of the gradients (see :func:`verify`).

    Args:
        settings: The experiment's settings.

    Returns:
        The verification.

    Raises:
        FileNotFoundError: If the experiment has not been run yet.
    """
    if not settings.check_path.exists():
        raise FileNotFoundError(
            f"{settings.check_path} not found: run the shadowing experiment "
            "first (lorenzderby run configs/shadowing.yaml)"
        )
    return _read_check(settings.check_path)


def print_check(check: dict) -> None:
    """Print the verification of the gradients.

    Args:
        check: The verification, from :func:`verify`.
    """
    print(
        f"LSS adjoint gradient vs tangent Jacobian: max difference "
        f"{check['adjoint_vs_tangent']:.1e}"
    )
    for prob, t in check["timing"].items():
        print(
            f"  {get_problem(prob).label}: forward run {t['run_ms']:.2f} ms; LSS gradient "
            f"costs {t['adjoint']:.0f} forward runs of computing, LSS Jacobian "
            f"{t['tangent']:.0f}"
        )
    print("Misfit gradient against a reference from averaged finite differences (40 unknowns):")
    for pt in check["points"]:
        print(f"  at {pt['name']} (|gradient| {pt['ref_norm']:.0f}):")
        for k in pt["cos"]:
            print(
                f"    {k:36s} cosine {np.mean(pt['cos'][k]):+.2f} "
                f"(min {np.min(pt['cos'][k]):+.2f}), length ratio {pt['norm'][k]:.3g}"
            )


# --------------------------------------------------------------------------
# Optimizer runs
# --------------------------------------------------------------------------
def run_job(settings: Settings, job: tuple) -> list:
    """Run one optimizer driven by LSS.

    Args:
        settings: The experiment's settings.
        job: ``(problem, method, learning_rate, seed)``.

    Returns:
        One ``(problem, key, record)``. The record holds when each target was
        met and the estimate then, the runs made, the numbers of adjoint and
        tangent LSS solves, whether the run diverged, the RMSE of every
        iterate, and the final estimate.
    """
    prob, method, lr, seed = job
    S, P = settings, get_problem(prob)
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=P.n)
    opt = (
        Optimizer(method, lr, weight_decay=S.weight_decay[prob])
        if method in FIRST_ORDER_METHODS
        else None
    )
    b_par, eye = P.forcing_jacobian, np.eye(P.n)
    log, rmse, J = TargetLog(S.targets, P.n), [], None
    runs = n_adj = n_tan = 0
    diverged = False
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(S.max_iterations[prob]):
            W, s = run_model(P, v)
            runs += 1
            rmse.append(float(np.linalg.norm(s) / np.sqrt(P.n_y)))
            if not np.isfinite(rmse[-1]):
                diverged = True
                break
            log.update(rmse[-1], runs, P.to_phi(v))
            if log.done:
                break
            try:
                if opt is not None:
                    g = LSS(W, P.dt).gradient(P.r_sqrt_inv.T @ s, b_par)
                    n_adj += 1
                    v = opt.step(v, g)
                else:
                    if J is None or method == "GN":
                        J = P.r_sqrt_inv @ LSS(W, P.dt).jacobian(b_par)
                        n_tan += 1
                    v = v - lr * np.linalg.solve(J.T @ J + eye, J.T @ s + v)
            except np.linalg.LinAlgError:
                diverged = True
                break
            if not np.all(np.isfinite(v)) or np.abs(v).max() > S.v_bound:
                diverged = True
                break
    rec = dict(
        hit_runs=log.runs,
        hit_phi=log.phi,
        total_runs=runs,
        n_adj=n_adj,
        n_tan=n_tan,
        diverged=diverged,
        rmse=np.array(rmse),
        phi_end=np.full(P.n, np.nan) if diverged else P.to_phi(v),
    )
    return [(prob, (method, lr, seed), rec)]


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
        forcing error ``"err"``, ``"diverged"`` and ``"compute"``: the runs
        plus the computing time of the LSS solves in units of forward runs.
    """
    out = common.summarise(settings, results, prob, cfg, target, extra=("diverged",))
    t = load_check(settings)["timing"][prob]
    # LSS solves made before the target was reached: one per run but the last
    solves = np.maximum(out["runs"] - 1, 0)
    if cfg[0] in FIRST_ORDER_METHODS:
        extra = solves * t["adjoint"]
    elif cfg[0] == "GN":
        extra = solves * t["tangent"]
    else:
        extra = np.minimum(solves, 1) * t["tangent"]
    out["compute"] = out["runs"] + extra
    return out


def best(settings: Settings, results: dict, prob: str, method: str, target: float) -> dict:
    """Return the summary of a method at its tuned learning rate.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        method: Name of the method.
        target: Target RMSE.

    Returns:
        The summary of the setting the tuning rule prefers.
    """
    return pick_best(
        (
            summarise(settings, results, prob, cfg, target)
            for cfg in settings.configs[prob]
            if cfg[0] == method
        ),
        settings.reliable,
    )


def ranking_rows(settings: Settings, results: dict, prob: str, target: float) -> list[tuple]:
    """Return this experiment's rows for a ranking of methods.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        target: Target RMSE.

    Returns:
        ``(label, summary, colour)`` for each method at its tuned setting.
    """
    return [(LABELS[m], best(settings, results, prob, m, target), INK) for m in METHODS]


def write_tables(settings: Settings, results: dict) -> None:
    """Print the verification; write the summary table and the table of every setting.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S = settings
    print_check(load_check(S))
    head = (
        "problem",
        "method",
        "target_rmse",
        "lr",
        "success_pct",
        "mean_runs",
        "p05_runs",
        "p95_runs",
        "mean_cost_incl_lss_computing",
        "diverged_pct",
        "median_rms_err",
    )

    def row(prob, d, t):
        """Format the row of one setting."""
        return (
            prob,
            d["cfg"][0],
            t,
            f"{d['cfg'][1]:g}",
            *common.run_stats(d),
            f"{d['compute'].mean():.0f}",
            f"{100 * d['diverged'].mean():.0f}",
            f"{np.nanmedian(d['err']):.2f}",
        )

    rows, full = [head], [head]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for prob in S.problems:
            for m in METHODS:
                rows += [row(prob, best(S, results, prob, m, t), t) for t in S.targets]
            for cfg in S.configs[prob]:
                full += [row(prob, summarise(S, results, prob, cfg, t), t) for t in S.targets]
    write_csv(S.results_dir / "shadowing_summary.csv", rows)
    path = write_csv(S.results_dir / "shadowing_all_settings.csv", full)
    print_rows(rows, keep=lambda r: r[2] in ("target_rmse", 1.0, 1.2))
    print(f"(every setting: {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import shadowing as plot

    return plot.make_figure(settings, results)
