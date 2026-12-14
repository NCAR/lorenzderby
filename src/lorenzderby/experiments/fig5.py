"""Figure 5 of the paper, with SGD-style optimizers added to the race.

Test problem (Section 4.2 of the paper): the constant forcing of a 40-variable
Lorenz-96 model, estimated from 80 noisy time-averaged statistics. The forward
model, the data and the TEKI, ETKI, UKI and IEKF implementations are the
authors', unmodified, and the experiment loops follow
``main/run_l96_const_f_exp.py`` of their archive.

Added here: plain SGD, SGD with momentum, Adam and AdamW. They minimise the
same regularised loss (Eq. 2 of the paper) in the whitened coordinate, start
from one prior draw (like Levenberg-Marquardt in the paper) and stop on the
same accuracy-based criterion (RMSE below target).

The forward model is a noisy black box, so "the gradient" has to be chosen:

* a central finite difference with half-width ``h`` (two forward runs per
  iteration, fresh initial-condition noise in each); a wide stencil smooths
  the loss;
* the exact gradient of the sampled loss from a tangent-linear model
  (``"exact"``), which is what backpropagation through the rollout would
  return;
* as a control, pure noise in place of a gradient (``"noise"``): because every
  method stops as soon as one noisy RMSE check passes, a random walk through
  the basin "succeeds" fairly often, and that is the baseline a gradient has
  to beat.

Cost accounting follows the paper's code: the single forward run used each
iteration to check the RMSE of the current estimate is not counted, for any
method. Settings are tuned by the paper's criterion, fewest forward runs on
average.

Results are kept in three groups: ``eki`` with keys ``(method, target,
ensemble_size, seed)``, ``lm`` with keys ``(seed,)`` and ``grad`` with keys
``(optimizer, learning_rate, gradient, seed)``, where ``gradient`` is a
half-width, ``"exact"`` or ``"noise"``.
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
from lorenzderby.gradients import finite_difference, tangent
from lorenzderby.optimizers import Optimizer
from lorenzderby.problems import get_problem
from lorenzderby.tables import print_rows, write_csv

NAME = "fig5"
PROBLEM = "const"
KEY_FIELDS = {
    "eki": ("method", "target", "ensemble_size", "seed"),
    "lm": ("seed",),
    "grad": ("optimizer", "learning_rate", "gradient", "seed"),
}
CHUNKSIZE = 8
EXACT = "exact"
NOISE = "noise"
UKI_SIZE = 3  # sigma points of UKI with one unknown


@dataclass(frozen=True)
class Settings(BaseSettings):
    """Settings of the Figure 5 experiment.

    Attributes:
        max_iter: Iteration cap of every method.
        eki_methods: Ensemble methods, in plotting order.
        ensemble_sizes: Ensemble sizes searched for TEKI, ETKI and IEKF.
        grad_methods: SGD-style optimizers, in plotting order.
        momentum: Momentum of SGD with momentum.
        adam_betas: Decay rates of Adam's moment estimates.
        adam_eps: Adam's term for numerical stability.
        weight_decay: Weight decay of AdamW; 1 is the prior precision in
            whitened units.
        lr_grid: Learning rates searched for each optimizer.
        h_main: Finite-difference half-width, in units of the forcing, of the
            main panels.
        h_sweep: Half-widths swept in the gradient panel.
        noise_scale: Standard deviation of the noise control. As large as
            typical exact gradients, so that the prior term is negligible, as
            it is for those.
        noise_methods: Optimizers also run on the noise control.
        v_bound: A run counts as diverged once the whitened unknown exceeds
            this in absolute value.
    """

    max_iter: int
    eki_methods: tuple[str, ...]
    ensemble_sizes: tuple[int, ...]
    grad_methods: tuple[str, ...]
    momentum: float
    adam_betas: tuple[float, float]
    adam_eps: float
    weight_decay: float
    lr_grid: dict[str, tuple[float, ...]]
    h_main: float
    h_sweep: tuple[float, ...]
    noise_scale: float
    noise_methods: tuple[str, ...]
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
            ensemble_sizes=ints(ens["sizes"]),
            grad_methods=tuple(opt["methods"]),
            momentum=float(opt["momentum"]),
            adam_betas=floats(opt["adam_betas"]),
            adam_eps=float(opt["adam_eps"]),
            weight_decay=float(opt["adamw_decay"]),
            lr_grid={m: floats(v) for m, v in opt["learning_rates"].items()},
            h_main=float(grad["half_width"]),
            h_sweep=floats(grad["sweep"]),
            noise_scale=float(grad["noise_scale"]),
            noise_methods=tuple(grad["noise_methods"]),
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

    def sizes(self, method: str) -> tuple[int, ...]:
        """Return the ensemble sizes run for a method.

        Args:
            method: Name of the ensemble method.

        Returns:
            The sizes; UKI has a fixed number of sigma points.
        """
        return (UKI_SIZE,) if method == "UKI" else self.ensemble_sizes


# --------------------------------------------------------------------------
# Optimizer runs
# --------------------------------------------------------------------------
def misfit_grad(settings: Settings, v: np.ndarray, h) -> np.ndarray:
    """Return a gradient of the data misfit with respect to ``v``.

    Args:
        settings: The experiment's settings.
        v: Whitened unknown, shape ``(1,)``.
        h: Finite-difference half-width in units of the forcing, ``"exact"``
            for the tangent-linear gradient or ``"noise"`` for the control.

    Returns:
        The gradient estimate, shape ``(1,)``.
    """
    P = get_problem(PROBLEM)
    if h == EXACT:
        return tangent.misfit_gradient(P, v)
    if h == NOISE:
        return np.random.normal(0, settings.noise_scale, size=1)
    return finite_difference.central_difference(P, v, h)


def eki_job(settings: Settings, method: str, target: float, seed: int) -> list:
    """Run one experiment of an ensemble method over its ensemble sizes.

    The loop over ensemble sizes within one seeded random stream follows
    ``run_teki``, ``run_etki``, ``run_iekf`` and ``run_uki`` of the reference
    archive.

    Args:
        settings: The experiment's settings.
        method: ``"TEKI"``, ``"ETKI"``, ``"UKI"`` or ``"IEKF"``.
        target: Target RMSE.
        seed: Seed of the experiment.

    Returns:
        One ``("eki", key, record)`` per ensemble size. A record holds the
        forward runs used, whether the target was reached and the estimate.
    """
    P, eka = get_problem(PROBLEM), reference.load().eka
    np.random.seed(seed)
    kw = dict(min_rmse=target, method="rmse", tol_x=1e-4, tol_f=1e-4, max_iter=settings.max_iter)
    out = []
    with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
        if method == "UKI":
            u, f, ex = eka.UKI(P.forward, P.args, P.y, P.R, P.mu, P.B, **kw)
            rec = dict(runs=float(f), reached=bool(ex == 1), phi=float(u[0, 0]))
            return [("eki", (method, target, UKI_SIZE, seed), rec)]
        fn = {"TEKI": eka.TEKI, "ETKI": eka.ETKI, "IEKF": eka.IEKF}[method]
        for ne in settings.ensemble_sizes:
            u0 = np.random.normal(0, 1, size=(1, ne))
            try:
                u, f, ex = fn(P.forward, u0, P.args, P.y, P.R, P.mu, P.B, **kw)
                rec = dict(runs=float(f), reached=bool(ex == 1), phi=float(np.mean(u)))
            except (np.linalg.LinAlgError, ValueError):
                rec = dict(runs=float(settings.max_iter * ne), reached=False, phi=np.nan)
            out.append(("eki", (method, target, ne, seed), rec))
    return out


def lm_job(settings: Settings, seed: int) -> list:
    """Run Levenberg-Marquardt with finite differences, as in the paper.

    Follows ``run_lmfd`` of the reference archive: SciPy's solver with its
    default finite-difference step, from one prior draw.

    Args:
        settings: The experiment's settings.
        seed: Seed of the experiment.

    Returns:
        One ``("lm", key, record)`` with the start, the estimate, the number
        of residual evaluations and the RMSE of the estimate.
    """
    P = get_problem(PROBLEM)
    np.random.seed(seed)
    u = np.random.normal(0, 1, size=1)
    sol = least_squares(
        P.residual,
        u,
        args=(*P.args, P.y, P.r_sqrt_inv, P.mu, P.b_sqrt),
        method="lm",
        xtol=1e-8,
        ftol=1e-8,
    )
    rec = dict(
        phi0=float(P.to_phi(u)[0]),
        phi=float(P.to_phi(sol.x)[0]),
        nfev=int(sol.nfev),
        rmse=float(P.rmse(sol.x)),
    )
    return [("lm", (seed,), rec)]


def grad_job(settings: Settings, name: str, lr: float, h, seed: int) -> list:
    """Run one experiment of an SGD-style optimizer.

    The run continues until the strictest target is met; laxer targets are
    read off the same trajectory (identical to a rerun with the same seed,
    since the iteration does not depend on the target).

    Args:
        settings: The experiment's settings.
        name: Name of the optimizer.
        lr: Learning rate.
        h: Gradient source: a half-width, ``"exact"`` or ``"noise"``.
        seed: Seed of the experiment.

    Returns:
        One ``("grad", key, record)`` with the estimates and RMSE checks of
        every iteration and whether the run diverged.
    """
    P = get_problem(PROBLEM)
    np.random.seed(seed)
    v = np.random.normal(0, 1, size=1)  # one prior draw, as for LM
    opt = settings.optimizer(name, lr)
    phis, rmses, diverged = [float(P.to_phi(v)[0])], [], False
    with np.errstate(all="ignore"):
        for _ in range(settings.max_iter):
            v = opt.step(v, misfit_grad(settings, v, h))
            if not np.isfinite(v[0]) or abs(v[0]) > settings.v_bound:
                diverged = True
                break
            phis.append(float(P.to_phi(v)[0]))
            rmses.append(float(P.rmse(v)))
            if rmses[-1] < min(settings.targets):
                break
    rec = dict(phi=np.array(phis), rmse=np.array(rmses), diverged=diverged)
    return [("grad", (name, lr, h, seed), rec)]


def jobs(settings: Settings) -> list[tuple]:
    """List every optimizer run of the experiment.

    Args:
        settings: The experiment's settings.

    Returns:
        The jobs, each a tuple starting with its kind (``"eki"``, ``"lm"`` or
        ``"grad"``).
    """
    S, seeds = settings, settings.seeds
    out = [("eki", m, t, s) for m in S.eki_methods for t in S.targets for s in seeds]
    out += [("lm", s) for s in seeds]
    for name in S.grad_methods:
        for h in (*S.h_sweep, EXACT):
            out += [("grad", name, lr, h, s) for lr in S.lr_grid[name] for s in seeds]
    for name in S.noise_methods:
        out += [("grad", name, lr, NOISE, s) for lr in S.lr_grid[name] for s in seeds]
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
        method, target, seed = rest
        return (method, target, settings.sizes(method)[0], seed) in results["eki"]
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


def loss_curve(seed: int, phis: np.ndarray) -> np.ndarray:
    """Sample one realisation of the noisy loss (Eq. 2) along the forcing.

    Args:
        seed: Seed of the realisation.
        phis: Forcings at which to evaluate the loss.

    Returns:
        The loss at each forcing, each from its own forward run.
    """
    P = get_problem(PROBLEM)
    np.random.seed(seed)
    return np.array(
        [P.misfit((p - P.mu) / P.b_sqrt) + 0.5 * ((p - P.mu[0]) / P.b_sqrt[0]) ** 2 for p in phis]
    ).ravel()


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------
def summarise_eki(settings: Settings, results: dict) -> dict:
    """Summarise the ensemble methods at their optimal ensemble sizes.

    The optimal size is the paper's: fewest forward runs on average.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        For each ``(method, target)``: the optimal size ``"ne"``, runs per
        iteration ``"per_iter"``, and per experiment ``"runs"``, ``"iters"``,
        ``"ok"`` and the estimate ``"phi"``; also ``"mean_runs_by_ne"``.
    """
    S, out = settings, {}
    for m in S.eki_methods:
        nes = S.sizes(m)
        for t in S.targets:
            recs = [[results["eki"][(m, t, ne, s)] for ne in nes] for s in S.seeds]
            runs = np.array([[r["runs"] for r in row] for row in recs], float)
            ok = np.array([[r["reached"] for r in row] for row in recs], bool)
            phi = np.array([[r["phi"] for r in row] for row in recs], float)
            j = int(np.argmin(runs.mean(0)))
            out[(m, t)] = dict(
                ne=nes[j],
                per_iter=nes[j],
                runs=runs[:, j],
                iters=runs[:, j] / nes[j],
                ok=ok[:, j],
                phi=phi[:, j],
                mean_runs_by_ne=dict(zip(nes, runs.mean(0), strict=True)),
            )
    return out


def _first_hit(settings: Settings, run: dict, target: float) -> tuple:
    """Find where one trajectory first meets a target.

    Args:
        settings: The experiment's settings.
        run: A record of the ``grad`` group.
        target: Target RMSE.

    Returns:
        Iterations used, whether the target was reached, and the estimate.
    """
    hit = np.nonzero(run["rmse"] < target)[0]
    if len(hit):
        k = hit[0] + 1
        return k, True, run["phi"][k]
    return settings.max_iter, False, (np.nan if run["diverged"] else run["phi"][-1])


def summarise_grad(settings: Settings, results: dict, h) -> dict:
    """Summarise the SGD-style optimizers for one gradient source.

    The learning rate is tuned by the paper's criterion, fewest forward runs
    on average.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        h: Gradient source: a half-width, ``"exact"`` or ``"noise"``.

    Returns:
        For each ``(optimizer, target)``: the tuned learning rate ``"lr"``,
        runs per iteration ``"per_iter"``, and per experiment ``"iters"``,
        ``"runs"``, ``"ok"``, the estimate ``"phi"`` and ``"diverged"``.
    """
    S, out = settings, {}
    per_iter = 2  # 2 forward runs (or 1 tangent run)
    for name in S.noise_methods if h == NOISE else S.grad_methods:
        for t in S.targets:
            best = None
            for lr in S.lr_grid[name]:
                recs = [results["grad"][(name, lr, h, s)] for s in S.seeds]
                hits = [_first_hit(S, r, t) for r in recs]
                iters = np.array([x[0] for x in hits], float)
                cand = dict(
                    lr=lr,
                    per_iter=per_iter,
                    iters=iters,
                    runs=per_iter * iters,
                    ok=np.array([x[1] for x in hits]),
                    phi=np.array([x[2] for x in hits], float),
                    diverged=np.array([r["diverged"] for r in recs]),
                )
                if best is None or cand["runs"].mean() < best["runs"].mean():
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
        SGD-style optimizers with the main finite-difference half-width.
    """
    return {
        **summarise_eki(settings, results),
        **summarise_grad(settings, results, settings.h_main),
    }


def write_tables(settings: Settings, results: dict) -> None:
    """Write ``fig5_summary.csv`` and print its main rows.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S, lm = settings, results["lm"]
    truth = get_problem(PROBLEM).truth[0]
    eki = summarise_eki(S, results)
    sweep = {h: summarise_grad(S, results, h) for h in (*S.h_sweep, EXACT, NOISE)}
    grad = sweep[S.h_main]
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
            "median_phi",
            "mean_abs_err_phi",
        )
    ]

    def add(label, gradient, t, setting, d):
        """Append the row of one method, gradient source and target."""
        if not np.isfinite(d["phi"]).any():  # every run diverged
            d = {**d, "phi": np.full(1, np.nan)}
        rows.append(
            (
                label,
                gradient,
                t,
                setting,
                d["per_iter"],
                f"{d['runs'].mean():.1f}",
                f"{np.percentile(d['runs'], 5):.0f}",
                f"{np.percentile(d['runs'], 95):.0f}",
                f"{d['iters'].mean():.2f}",
                f"{100 * d['ok'].mean():.0f}",
                f"{np.nanmedian(d['phi']):.2f}",
                f"{np.nanmean(np.abs(d['phi'] - truth)):.2f}",
            )
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for t in S.targets:
            for m in S.eki_methods:
                add(m, "ensemble", t, f"ne={eki[(m, t)]['ne']}", eki[(m, t)])
            for m in S.grad_methods:
                add(m, f"FD h={S.h_main}", t, f"lr={grad[(m, t)]['lr']:g}", grad[(m, t)])
        for h, g in sweep.items():
            if h == S.h_main:
                continue
            label = {EXACT: "exact (tangent-linear)", NOISE: "none (noise control)"}.get(h)
            for (m, t), d in g.items():
                add(m, label or f"FD h={h:g}", t, f"lr={d['lr']:g}", d)
    lm_rmse = np.array([lm[(s,)]["rmse"] for s in S.seeds])
    lm_phi = np.array([lm[(s,)]["phi"] for s in S.seeds])
    lm_nfev = np.array([lm[(s,)]["nfev"] for s in S.seeds], float)
    for t in S.targets:
        rows.append(
            (
                "LM",
                "FD (scipy default step)",
                t,
                "-",
                "-",
                f"{lm_nfev.mean():.1f}",
                f"{np.percentile(lm_nfev, 5):.0f}",
                f"{np.percentile(lm_nfev, 95):.0f}",
                "-",
                f"{100 * np.mean(lm_rmse < t):.0f}",
                f"{np.median(lm_phi):.2f}",
                f"{np.mean(np.abs(lm_phi - truth)):.2f}",
            )
        )
    path = write_csv(S.results_dir / "fig5_summary.csv", rows)
    n_main = 1 + len(S.targets) * (len(S.eki_methods) + len(S.grad_methods))
    shown = rows[:n_main] + rows[-len(S.targets) :]
    print_rows(rows, keep=lambda r: r in shown)
    print(f"(full table incl. gradient sweep: {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import fig5 as plot

    return plot.make_figure(settings, results)
