"""Figure 6 of the paper, with SGD-style optimizers added to the race.

Test problem (Section 4.3 of the paper): the forcing at each of the 40 grid
points of a Lorenz-96 model, estimated from 80 noisy time-averaged statistics.
The forward model, the data and the TEKI, ETKI, UKI and IEKF implementations
are the authors', unmodified. The experiment loops follow
``main/run_ml96_exp.py`` of their archive, with one economy: each ensemble run
is carried to the strictest target once, and the costs for the laxer targets
are read off the same RMSE history instead of from further runs. The
iteration does not depend on the target, so this is the same experiment; only
the random-number stream of later ensemble sizes differs.

Added here: plain SGD, SGD with momentum, Adam and AdamW, as in
:mod:`lorenzderby.experiments.fig5`, with two sources of gradients:

* random-direction central differences (SPSA) along ``k`` random sign
  vectors, ``2 k`` forward runs per iteration; ``k`` is tuned together with
  the learning rate, as the paper tunes the ensemble size;
* the exact gradient of the sampled loss from a discrete adjoint
  (``"exact"``), which is what backpropagation through the rollout would
  return.

Settings are tuned by the rule of :mod:`lorenzderby.tuning`. For the ensemble
methods this gives the paper's choice whenever the cheapest ensemble size is
reliable.

Cost accounting follows the paper's code: the single forward run used each
iteration to check the RMSE of the current estimate is not counted, for any
method.

Results are kept in three groups: ``eki`` with keys ``(method, ensemble_size,
seed)``, ``lm`` with keys ``(seed,)`` and ``grad`` with keys ``(optimizer,
learning_rate, directions, seed)``, where ``directions`` is ``k`` or
``"exact"``.
"""

from __future__ import annotations

import contextlib
import io
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from lorenzderby import reference
from lorenzderby.config import BaseSettings, floats, ints
from lorenzderby.gradients import adjoint
from lorenzderby.gradients.finite_difference import random_direction_gradient
from lorenzderby.optimizers import Optimizer
from lorenzderby.problems import get_problem
from lorenzderby.tables import print_rows, write_csv
from lorenzderby.tuning import TargetLog, rank_key

NAME = "fig6"
PROBLEM = "grid"
KEY_FIELDS = {
    "eki": ("method", "ensemble_size", "seed"),
    "lm": ("seed",),
    "grad": ("optimizer", "learning_rate", "directions", "seed"),
}
CHUNKSIZE = 1
EXACT = "exact"


@dataclass(frozen=True)
class Settings(BaseSettings):
    """Settings of the Figure 6 experiment.

    Attributes:
        max_iter: Iteration cap of every method.
        eki_methods: Ensemble methods, in plotting order.
        ensemble_sizes: Ensemble sizes scanned for each ensemble method.
        grad_methods: SGD-style optimizers, in plotting order.
        momentum: Momentum of SGD with momentum.
        adam_betas: Decay rates of Adam's moment estimates.
        adam_eps: Adam's term for numerical stability.
        weight_decay: Weight decay of AdamW.
        lr_grid: Learning rates searched for each optimizer.
        k_grid: Numbers of random directions per gradient that are searched.
        h_fd: Finite-difference step along each random direction, in whitened
            units.
        exact_methods: Optimizers also run on the exact (adjoint) gradient.
        exact_cost: Cost of one adjoint gradient in forward runs.
        v_bound: A run counts as diverged once a whitened unknown exceeds this
            in absolute value.
    """

    max_iter: int
    eki_methods: tuple[str, ...]
    ensemble_sizes: dict[str, tuple[int, ...]]
    grad_methods: tuple[str, ...]
    momentum: float
    adam_betas: tuple[float, float]
    adam_eps: float
    weight_decay: float
    lr_grid: dict[str, tuple[float, ...]]
    k_grid: tuple[int, ...]
    h_fd: float
    exact_methods: tuple[str, ...]
    exact_cost: int
    v_bound: float

    @classmethod
    def from_dict(cls, raw: dict) -> Settings:
        """Build the settings from the mapping read from YAML.

        Args:
            raw: The YAML mapping.

        Returns:
            The settings.
        """
        ens, opt, grad = raw["ensemble"], raw["optimizers"], raw["gradient"]
        return cls(
            **cls.common(raw),
            max_iter=int(raw["max_iterations"]),
            eki_methods=tuple(ens["methods"]),
            ensemble_sizes={m: ints(v) for m, v in ens["sizes"].items()},
            grad_methods=tuple(opt["methods"]),
            momentum=float(opt["momentum"]),
            adam_betas=floats(opt["adam_betas"]),
            adam_eps=float(opt["adam_eps"]),
            weight_decay=float(opt["adamw_decay"]),
            lr_grid={m: floats(v) for m, v in opt["learning_rates"].items()},
            k_grid=ints(grad["directions"]),
            h_fd=float(grad["step"]),
            exact_methods=tuple(grad["exact_methods"]),
            exact_cost=int(grad["exact_cost"]),
            v_bound=float(raw["v_bound"]),
        )

    def optimizer(self, name: str, lr: float) -> Optimizer:
        """Create an SGD-style optimizer with this experiment's hyperparameters.

        Args:
            name: Name of the optimizer.
            lr: Learning rate.

        Returns:
            The optimizer.
        """
        return Optimizer(
            name,
            lr,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
            betas=self.adam_betas,
            eps=self.adam_eps,
        )


# --------------------------------------------------------------------------
# Optimizer runs
# --------------------------------------------------------------------------
class Recorder:
    """Wraps the forward model to log the RMSE of the ensemble mean.

    The reference routines call the model once for the initial mean and then,
    in every iteration, once per ensemble member and once for the new mean.

    Attributes:
        ne: Ensemble size.
        calls: Calls of the forward model so far.
        hist: RMSE of each ensemble mean, the initial one first.
    """

    def __init__(self, ne: int):
        """Start recording.

        Args:
            ne: Ensemble size of the run that will be recorded.
        """
        self.problem = get_problem(PROBLEM)
        self.ne, self.calls, self.hist = ne, 0, []

    def __call__(self, phi: np.ndarray, *args) -> np.ndarray:
        """Run the forward model, logging the RMSE if this is a run at the mean.

        Args:
            phi: The forcings.
            *args: Remaining arguments of the forward model.

        Returns:
            The model output.
        """
        out = self.problem.forward(phi, *args)
        if self.calls % (self.ne + 1) == 0:
            self.hist.append(self.problem.rmse_of(out))
        self.calls += 1
        return out


def eki_job(settings: Settings, method: str, seed: int) -> list:
    """Run one experiment of an ensemble method over its ensemble sizes.

    The loop over ensemble sizes within one seeded random stream follows
    ``run_teki``, ``run_etki``, ``run_iekf`` and ``run_uki`` of the reference
    archive.

    Args:
        settings: The experiment's settings.
        method: ``"TEKI"``, ``"ETKI"``, ``"UKI"`` or ``"IEKF"``.
        seed: Seed of the experiment.

    Returns:
        One ``("eki", key, record)`` per ensemble size. A record holds the RMSE
        of the ensemble mean after every iteration and the final estimate.
    """
    P, eka = get_problem(PROBLEM), reference.load().eka
    np.random.seed(seed)
    kw = dict(
        min_rmse=min(settings.targets),
        method="rmse",
        tol_x=1e-4,
        tol_f=1e-4,
        max_iter=settings.max_iter,
    )
    out = []
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
        for ne in settings.ensemble_sizes[method]:
            rec = Recorder(ne)
            try:
                if method == "UKI":
                    u, _, _ = eka.UKI(rec, P.args, P.y, P.R, P.mu, P.B, **kw)
                    est = u[:, 0]
                else:
                    fn = {"TEKI": eka.TEKI, "ETKI": eka.ETKI, "IEKF": eka.IEKF}[method]
                    u, _, _ = fn(
                        rec,
                        np.random.normal(0, 1, size=(P.n, ne)),
                        P.args,
                        P.y,
                        P.R,
                        P.mu,
                        P.B,
                        **kw,
                    )
                    est = u.mean(1)
            except (np.linalg.LinAlgError, ValueError):
                est = np.full(P.n, np.nan)
            out.append(("eki", (method, ne, seed), dict(rmse=np.array(rec.hist[1:]), phi=est)))
    return out


def lm_job(settings: Settings, seed: int) -> list:
    """Run Levenberg-Marquardt with finite differences, as in the paper.

    Args:
        settings: The experiment's settings.
        seed: Seed of the experiment.

    Returns:
        One ``("lm", key, record)`` with the estimate, the number of residual
        evaluations, the RMSE of the estimate and how far the solver moved
        from its start, relative to the start's norm.
    """
    P = get_problem(PROBLEM)
    np.random.seed(seed)
    u = np.random.normal(0, 1, size=P.n)
    sol = least_squares(
        P.residual,
        u,
        args=(*P.args, P.y, P.r_sqrt_inv, P.mu, P.b_sqrt),
        method="lm",
        xtol=1e-8,
        ftol=1e-8,
    )
    rec = dict(
        phi=P.to_phi(sol.x),
        nfev=int(sol.nfev),
        rmse=float(P.rmse(sol.x)),
        moved=float(np.linalg.norm(sol.x - u) / np.linalg.norm(u)),
    )
    return [("lm", (seed,), rec)]


def grad_job(settings: Settings, name: str, lr: float, k, seed: int) -> list:
    """Run one experiment of an SGD-style optimizer.

    The run continues until the strictest target is met; laxer targets are
    read off the same trajectory.

    Args:
        settings: The experiment's settings.
        name: Name of the optimizer.
        lr: Learning rate.
        k: Number of random directions per gradient, or ``"exact"`` for the
            adjoint gradient.
        seed: Seed of the experiment.

    Returns:
        One ``("grad", key, record)`` with the RMSE check of every iteration,
        which targets were met and the estimates then, the last estimate, and
        whether the run diverged.
    """
    P = get_problem(PROBLEM)
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=P.n)  # one prior draw, as for LM
    opt = settings.optimizer(name, lr)
    hist, log, diverged = [], TargetLog(settings.targets, P.n), False
    with np.errstate(all="ignore"):
        for _ in range(settings.max_iter):
            g = (
                adjoint.misfit_gradient(P, v)
                if k == EXACT
                else random_direction_gradient(P.misfit, v, settings.h_fd, k)
            )
            v = opt.step(v, g)
            if not np.all(np.isfinite(v)) or np.abs(v).max() > settings.v_bound:
                diverged = True
                break
            hist.append(float(P.rmse(v)))
            log.update(hist[-1], len(hist), P.to_phi(v))
            if log.done:
                break
    last = np.full(P.n, np.nan) if diverged else P.to_phi(v)
    rec = dict(rmse=np.array(hist), hit=log.hit, hit_phi=log.phi, last=last, diverged=diverged)
    return [("grad", (name, lr, k, seed), rec)]


def jobs(settings: Settings) -> list[tuple]:
    """List every optimizer run of the experiment.

    Args:
        settings: The experiment's settings.

    Returns:
        The jobs, each a tuple starting with its kind (``"eki"``, ``"lm"`` or
        ``"grad"``).
    """
    S, seeds = settings, settings.seeds
    out = [("eki", m, s) for m in S.eki_methods for s in seeds]
    out += [("lm", s) for s in seeds]
    for name in S.grad_methods:
        out += [("grad", name, lr, k, s) for lr in S.lr_grid[name] for k in S.k_grid for s in seeds]
    for name in S.exact_methods:
        out += [("grad", name, lr, EXACT, s) for lr in S.lr_grid[name] for s in seeds]
    return out


def job_done(settings: Settings, job: tuple, results: dict) -> bool:
    """Tell whether the records of a job are already stored.

    Args:
        settings: The experiment's settings.
        job: The job.
        results: The results collected so far.

    Returns:
        ``True`` if the job need not be run.
    """
    kind, *rest = job
    if kind == "eki":
        method, seed = rest
        return (method, settings.ensemble_sizes[method][0], seed) in results["eki"]
    return tuple(rest) in results[kind]


def run_job(settings: Settings, job: tuple) -> list:
    """Run one job.

    Args:
        settings: The experiment's settings.
        job: A job from :func:`jobs`.

    Returns:
        The ``(group, key, record)`` tuples the job produced.
    """
    kind, *rest = job
    return {"eki": eki_job, "lm": lm_job, "grad": grad_job}[kind](settings, *rest)


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def iters_to(settings: Settings, hist: np.ndarray, target: float) -> tuple[int, bool]:
    """Find the iteration at which an RMSE history first meets a target.

    Args:
        settings: The experiment's settings.
        hist: RMSE after each iteration.
        target: Target RMSE.

    Returns:
        Iterations used (the cap if the target was missed) and whether the
        target was reached.
    """
    hit = np.nonzero(hist < target)[0]
    return (hit[0] + 1, True) if len(hit) else (settings.max_iter, False)


def summarise_eki(settings: Settings, results: dict) -> dict:
    """Summarise the ensemble methods at their tuned ensemble sizes.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        For each ``(method, target)``: the tuned size ``"ne"``, runs per
        iteration ``"per_iter"``, a ``"setting"`` label, and per experiment
        ``"iters"``, ``"runs"``, ``"ok"``, the RMSE histories ``"hist"`` and
        the estimates ``"phi"``.
    """
    S, out = settings, {}
    for m in S.eki_methods:
        for t in S.targets:
            best = None
            for ne in S.ensemble_sizes[m]:
                recs = [results["eki"][(m, ne, s)] for s in S.seeds]
                hits = [iters_to(S, r["rmse"], t) for r in recs]
                iters = np.array([h[0] for h in hits], float)
                cand = dict(
                    ne=int(ne),
                    per_iter=int(ne),
                    iters=iters,
                    runs=iters * ne,
                    ok=np.array([h[1] for h in hits]),
                    setting=f"ne={ne}",
                    hist=[r["rmse"] for r in recs],
                    phi=np.array([r["phi"] for r in recs]),
                )
                if best is None or rank_key(cand, S.reliable) < rank_key(best, S.reliable):
                    best = cand
            out[(m, t)] = best
    return out


def scan_eki(
    settings: Settings, results: dict, method: str, target: float, count_check_run: bool = False
) -> list[tuple[int, float, float]]:
    """Summarise an ensemble method at every ensemble size that was scanned.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        method: Name of the ensemble method.
        target: Target RMSE.
        count_check_run: Count the forward run at the ensemble mean that
            checks the RMSE after each iteration, which the paper leaves out.

    Returns:
        For each ensemble size: the size, the share of experiments reaching
        the target, and the mean forward runs.
    """
    out = []
    for ne in settings.ensemble_sizes[method]:
        hits = [
            iters_to(settings, results["eki"][(method, ne, s)]["rmse"], target)
            for s in settings.seeds
        ]
        iters = np.array([h[0] for h in hits], float)
        per_iter = ne + 1 if count_check_run else ne
        out.append((int(ne), np.mean([h[1] for h in hits]), (iters * per_iter).mean()))
    return out


def summarise_grad(settings: Settings, results: dict, names, ks) -> dict:
    """Summarise SGD-style optimizers at their tuned settings.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        names: The optimizers to summarise.
        ks: The numbers of random directions to choose from, or
            ``("exact",)``.

    Returns:
        For each ``(optimizer, target)``: the tuned ``"lr"`` and ``"k"``, runs
        per iteration ``"per_iter"``, a ``"setting"`` label, and per
        experiment ``"iters"``, ``"runs"``, ``"ok"``, ``"hist"``,
        ``"diverged"`` and the estimates ``"phi"``.
    """
    S, out = settings, {}
    for name in names:
        for t in S.targets:
            ti, best = S.target_index(t), None
            for lr in S.lr_grid[name]:
                for k in ks:
                    recs = [results["grad"][(name, lr, k, s)] for s in S.seeds]
                    hits = [iters_to(S, r["rmse"], t) for r in recs]
                    iters = np.array([h[0] for h in hits], float)
                    per_iter = S.exact_cost if k == EXACT else 2 * k
                    cand = dict(
                        lr=lr,
                        k=k,
                        per_iter=per_iter,
                        iters=iters,
                        runs=iters * per_iter,
                        ok=np.array([h[1] for h in hits]),
                        setting=f"lr={lr:g} k={k}",
                        hist=[r["rmse"] for r in recs],
                        diverged=np.array([r["diverged"] for r in recs]),
                        phi=np.array(
                            [r["hit_phi"][ti] if r["hit"][ti] else r["last"] for r in recs]
                        ),
                    )
                    if best is None or rank_key(cand, S.reliable) < rank_key(best, S.reliable):
                        best = cand
            out[(name, t)] = best
    return out


def summaries(settings: Settings, results: dict) -> dict:
    """Summarise every method at its tuned setting, for comparison figures.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        ``{(method, target): summary}`` for the ensemble methods and for the
        SGD-style optimizers with random-direction gradients.
    """
    return {
        **summarise_eki(settings, results),
        **summarise_grad(settings, results, settings.grad_methods, settings.k_grid),
    }


def write_tables(settings: Settings, results: dict) -> None:
    """Write ``fig6_summary.csv`` and print it.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S, P, lm = settings, get_problem(PROBLEM), results["lm"]
    eki = summarise_eki(S, results)
    grad = summarise_grad(S, results, S.grad_methods, S.k_grid)
    exact = summarise_grad(S, results, S.exact_methods, (EXACT,))
    rows = [
        (
            "method",
            "gradient",
            "target_rmse",
            "tuned_setting",
            "runs_per_iter",
            "mean_runs",
            "p05_runs",
            "p95_runs",
            "mean_iters",
            "success_pct",
            "median_forcing_rms_err",
        )
    ]

    def add(label, gradient, t, d):
        """Append the row of one method, gradient source and target."""
        err = P.rms_error(d["phi"])
        rows.append(
            (
                label,
                gradient,
                t,
                d["setting"],
                d["per_iter"],
                f"{d['runs'].mean():.0f}",
                f"{np.percentile(d['runs'], 5):.0f}",
                f"{np.percentile(d['runs'], 95):.0f}",
                f"{d['iters'].mean():.1f}",
                f"{100 * d['ok'].mean():.0f}",
                f"{np.nanmedian(err):.2f}"
                if (t == 1.0 or label not in S.eki_methods) and np.isfinite(err).any()
                else "-",
            )
        )

    lm_rmse = np.array([lm[(s,)]["rmse"] for s in S.seeds])
    nfev = np.array([lm[(s,)]["nfev"] for s in S.seeds], float)
    lm_err = P.rms_error(np.array([lm[(s,)]["phi"] for s in S.seeds]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for t in S.targets:
            for m in S.eki_methods:
                add(m, "ensemble", t, eki[(m, t)])
            for m in S.grad_methods:
                add(m, f"random-direction FD h={S.h_fd}", t, grad[(m, t)])
            for m in S.exact_methods:
                add(m, "exact (adjoint)", t, exact[(m, t)])
            rows.append(
                (
                    "LM",
                    "FD (scipy default step)",
                    t,
                    "-",
                    "-",
                    f"{nfev.mean():.0f}",
                    f"{np.percentile(nfev, 5):.0f}",
                    f"{np.percentile(nfev, 95):.0f}",
                    "-",
                    f"{100 * np.mean(lm_rmse < t):.0f}",
                    f"{np.median(lm_err):.2f}",
                )
            )
    path = write_csv(S.results_dir / "fig6_summary.csv", rows)
    print_rows(rows)
    print(
        f"LM: mean RMSE {lm_rmse.mean():.2f}, mean relative move from start "
        f"{np.mean([lm[(s,)]['moved'] for s in S.seeds]):.1e}"
    )
    print(f"(table saved to {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import fig6 as plot

    return plot.make_figure(settings, results)
