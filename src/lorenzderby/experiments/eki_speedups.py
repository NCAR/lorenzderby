"""Ensemble Kalman inversion with localized and symmetry-pooled covariances.

Can the ensemble methods of the paper be made faster on the 40-unknown
problem (its Figure 6) by using the structure of the problem?

The ensemble methods of the paper need 70 to 95 members: an ensemble can only
move within the span of its members, so 40 unknowns need more than 40. Two
standard ways of giving the sample covariances more structure are tested on
the paper's four methods (TEKI, ETKI, IEKF, UKI):

``"localized"``
    Every sample covariance is multiplied by a Gaspari-Cohn taper of the
    distance around the ring between the two grid points (covariance
    localization, as in ensemble weather forecasting).

``"pooled"``
    Covariances are assumed to depend only on the separation of the two grid
    points and are averaged over all 40 positions, because the model treats
    every grid point alike. Each member then gives 40 samples of the local
    response.

``"pooled-total"``
    As pooled, but deviations are taken from the mean over members *and* grid
    points instead of the ensemble mean at each grid point, so that
    differences between grid points count as samples too.

A taper can be combined with pooling. ``"plain"`` is the same code with
neither, which must reproduce the paper's method. For ETKI a second kind of
localization is tested as well:

``"local"``
    A separate transform for each grid point's forcing, computed from the
    data and prior terms within the taper's support of that grid point (local
    analysis, as in the local ensemble transform Kalman filter of Hunt et al.
    2007).

The update of each method is described in :mod:`lorenzderby.ensemble.steps`.
For UKI the ensemble size is the number of sigma points, ``2 r + 1`` for ``r``
random directions.

Start: prior draws (prior mean and covariance for UKI). Stopping rule and
iteration cap: the paper's (RMSE, Eq. 36, of one extra model run at the
ensemble mean). *Every* model run is counted here, including that extra run:
with ensembles of 2 to 5 it is no longer negligible.

Not applicable to the one-unknown problem (nothing to localize or pool).

Results are kept in the group ``grid``, with keys ``(method, variant,
ensemble_size, taper, seed)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from lorenzderby.config import BaseSettings, ints
from lorenzderby.ensemble import covariance, steps
from lorenzderby.experiments import common
from lorenzderby.plotting.style import COLORS
from lorenzderby.problems import get_problem
from lorenzderby.tables import print_rows, write_csv
from lorenzderby.tuning import TargetLog, pick_best

NAME = "eki_speedups"
PROBLEM = "grid"
KEY_FIELDS = {"grid": ("method", "variant", "ensemble_size", "taper", "seed")}
CHUNKSIZE = 4
VARIANTS = ("plain", "localized", "local", "pooled", "pooled-total")
VLABEL = {
    "plain": "this package",
    "localized": "localized",
    "local": "local analysis",
    "pooled": "symmetry-pooled",
    "pooled-total": "pooled incl. grid mean",
}


@dataclass(frozen=True)
class Settings(BaseSettings):
    """Settings of the ensemble speed-up experiment.

    Attributes:
        max_iter: Iteration cap.
        phi_bound: A run counts as diverged once a forcing is further than
            this from its prior mean.
        methods: Ensemble methods, in plotting order.
        grids: For each method and variant, the ensemble sizes and the taper
            half-widths (in grid points; ``None`` for no taper) that are tried.
    """

    max_iter: int
    phi_bound: float
    methods: tuple[str, ...]
    grids: dict[str, dict[str, tuple[tuple, tuple]]]

    @classmethod
    def from_dict(cls, raw: dict) -> Settings:
        """Build the settings from the mapping read from YAML.

        Args:
            raw: The YAML mapping.

        Returns:
            The settings.
        """
        grids = {
            m: {
                v: (ints(g["sizes"]), tuple(common.optional(int)(c) for c in g["tapers"]))
                for v, g in by_variant.items()
            }
            for m, by_variant in raw["grids"].items()
        }
        return cls(
            **cls.common(raw),
            max_iter=int(raw["max_iterations"]),
            phi_bound=float(raw["phi_bound"]),
            methods=tuple(raw["methods"]),
            grids=grids,
        )

    @property
    def problems(self) -> tuple[str, ...]:
        """The problems the experiment runs on."""
        return (PROBLEM,)

    @property
    def configs(self) -> tuple[tuple, ...]:
        """Every setting tried: ``(method, variant, ensemble_size, taper)``."""
        return tuple(
            (m, v, ne, c)
            for m in self.methods
            for v in VARIANTS
            if v in self.grids[m]
            for ne in self.grids[m][v][0]
            for c in self.grids[m][v][1]
        )


@lru_cache(maxsize=1)
def _context() -> steps.EnsembleContext:
    """Build the matrices shared by the ensemble steps, once per process.

    Returns:
        The context of the 40-unknown problem.
    """
    return steps.make_context(get_problem(PROBLEM))


def run_job(settings: Settings, job: tuple) -> list:
    """Run one experiment of an ensemble method.

    Args:
        settings: The experiment's settings.
        job: ``(method, variant, ensemble_size, taper, seed)``.

    Returns:
        One ``("grid", key, record)``. The record holds the RMSE check of
        every iteration, which targets were met and the estimates then,
        whether the run diverged, and the final estimate.
    """
    method, variant, ne, c, seed = job
    S, P, ctx = settings, get_problem(PROBLEM), _context()
    np.random.seed(seed)
    taper = None if c is None or variant == "local" else covariance.taper_matrix(c, P.n)
    if method == "UKI":
        state = (P.mu.copy(), P.B.copy())

        def step(st):
            """Advance UKI by one iteration."""
            return steps.uki_step(ctx, st, variant, taper, (ne - 1) // 2)
    else:
        state = P.mu[:, None] + P.b_sqrt @ np.random.normal(0, 1, size=(P.n, ne))
        if variant == "local":
            domains = steps.local_domains(ctx, c)

            def step(st):
                """Advance ETKI with local analysis by one iteration."""
                return steps.etki_local_step(ctx, st, domains)
        else:
            fn = {"TEKI": steps.teki_step, "IEKF": steps.iekf_step, "ETKI": steps.etki_step}[method]

            def step(st):
                """Advance the ensemble by one iteration."""
                return fn(ctx, st, variant, taper)

    rmse, log, diverged, mean = [], TargetLog(S.targets, P.n), False, P.mu
    with np.errstate(all="ignore"):
        for _ in range(S.max_iter):
            try:
                state, mean = step(state)
            except np.linalg.LinAlgError:
                diverged = True
                break
            if not np.all(np.isfinite(mean)) or np.abs(mean - P.mu).max() > S.phi_bound:
                diverged = True
                break
            rmse.append(float(P.rmse_of(P.forward(mean, *P.args))))
            log.update(rmse[-1], len(rmse), mean)
            if log.done:
                break
    rec = dict(
        rmse=np.array(rmse),
        hit=log.hit,
        hit_phi=log.phi,
        diverged=diverged,
        phi_end=np.full(P.n, np.nan) if diverged else mean,
    )
    return [(PROBLEM, (method, variant, ne, c, seed), rec)]


def jobs(settings: Settings) -> list[tuple]:
    """List every optimizer run of the experiment.

    Args:
        settings: The experiment's settings.

    Returns:
        The jobs ``(method, variant, ensemble_size, taper, seed)``.
    """
    return [(*cfg, s) for cfg in settings.configs for s in settings.seeds]


def job_done(settings: Settings, job: tuple, results: dict) -> bool:
    """Tell whether the record of a job is already stored.

    Args:
        settings: The experiment's settings.
        job: The job.
        results: The results collected so far.

    Returns:
        ``True`` if the job need not be run.
    """
    return tuple(job) in results[PROBLEM]


def summarise(settings: Settings, results: dict, cfg: tuple, target: float) -> dict:
    """Summarise the experiments of one setting for one target.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        cfg: The setting.
        target: Target RMSE.

    Returns:
        The setting ``"cfg"`` and, per experiment, ``"ok"``, the iterations
        ``"iters"``, all forward runs ``"runs"``, the runs without the check
        run ``"runs_paper"``, the forcing error ``"err"`` and ``"diverged"``.
    """
    ne, ti = cfg[2], settings.target_index(target)
    recs = [results[PROBLEM][(*cfg, s)] for s in settings.seeds]
    ok = np.array([bool(r["hit"][ti]) for r in recs])
    iters = np.array(
        [
            np.nonzero(r["rmse"] < target)[0][0] + 1 if o else max(len(r["rmse"]), 1)
            for r, o in zip(recs, ok, strict=True)
        ],
        float,
    )
    phi = np.array([r["hit_phi"][ti] if o else r["phi_end"] for r, o in zip(recs, ok, strict=True)])
    return dict(
        cfg=cfg,
        ok=ok,
        iters=iters,
        runs=iters * (ne + 1),
        runs_paper=iters * ne,
        err=get_problem(PROBLEM).rms_error(phi),
        diverged=np.array([r["diverged"] for r in recs]),
    )


def best(
    settings: Settings,
    results: dict,
    method: str,
    variant: str,
    target: float,
    ne: int | None = None,
) -> dict:
    """Return the summary of a method and variant at its tuned setting.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        method: Name of the ensemble method.
        variant: Name of the variant.
        target: Target RMSE.
        ne: If given, only settings with this ensemble size are considered.

    Returns:
        The summary of the setting the tuning rule prefers.
    """
    return pick_best(
        (
            summarise(settings, results, cfg, target)
            for cfg in settings.configs
            if cfg[:2] == (method, variant) and ne in (None, cfg[2])
        ),
        settings.reliable,
    )


def ranking_rows(settings: Settings, results: dict, prob: str, target: float) -> list[tuple]:
    """Return this experiment's rows for a ranking of methods.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem; only ``"grid"`` has rows.
        target: Target RMSE.

    Returns:
        ``(label, summary, colour)`` for each method with each structured
        covariance, at its tuned setting.
    """
    if prob != PROBLEM:
        return []
    return [
        (f"{m}, {VLABEL[v]}", best(settings, results, m, v, target), COLORS[m])
        for m in settings.methods
        for v in VARIANTS[1:]
        if v in settings.grids[m]
    ]


def write_tables(settings: Settings, results: dict) -> None:
    """Write the summary table and the table of every setting; print the first.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S = settings
    head = (
        "method",
        "variant",
        "target_rmse",
        "n_e",
        "taper",
        "success_pct",
        "mean_iterations",
        "mean_runs_all",
        "p05_runs",
        "p95_runs",
        "mean_runs_excl_check",
        "diverged_pct",
        "median_rms_err",
    )

    def row(d, t):
        """Format the row of one setting."""
        m, v, ne, c = d["cfg"]
        return (
            m,
            v,
            t,
            ne,
            "none" if c is None else c,
            f"{100 * d['ok'].mean():.0f}",
            f"{d['iters'].mean():.1f}",
            f"{d['runs'].mean():.0f}",
            f"{np.percentile(d['runs'], 5):.0f}",
            f"{np.percentile(d['runs'], 95):.0f}",
            f"{d['runs_paper'].mean():.0f}",
            f"{100 * d['diverged'].mean():.0f}",
            f"{np.nanmedian(d['err']):.2f}",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = [head] + [
            row(best(S, results, m, v, t), t)
            for m in S.methods
            for v in VARIANTS
            if v in S.grids[m]
            for t in S.targets
        ]
        full = [head] + [
            row(summarise(S, results, cfg, t), t) for cfg in S.configs for t in S.targets
        ]
    summary = write_csv(S.results_dir / "eki_speedups_summary.csv", rows)
    path = write_csv(S.results_dir / "eki_speedups_all_settings.csv", full)
    print_rows(rows, keep=lambda r: r[2] in ("target_rmse", 1.0))
    print(f"(all targets: {summary}; every setting: {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import eki_speedups as plot

    return plot.make_figure(settings, results)
