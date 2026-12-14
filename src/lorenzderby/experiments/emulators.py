"""Emulate the model's statistics, then optimise the emulator with gradients.

Instead of differentiating the chaotic forward model, a smooth emulator of its
statistics is fitted to a set of forward runs, and the emulated loss ``L(v) =
0.5 |R^-1/2 (G_emu(v) - y)|^2 + 0.5 |v|^2`` is minimised with a gradient
method, using the emulator's exact gradient. Emulator evaluations are free;
only forward runs are counted, and every one of them is.

Procedure for one experiment:

1. run the model at ``n0`` draws from the prior (the initial design);
2. fit the emulator to every run made so far;
3. minimise the emulated loss;
4. run the model once at that minimiser: its RMSE (Eq. 36) is the stopping
   check, and the run joins the training set;
5. optionally add ``m`` more runs scattered around the minimiser; go to 2
   until the RMSE check passes or the cap on rounds is reached.

The emulators are those of :mod:`lorenzderby.emulators`: a Gaussian process
(``"gp"``) and a linear model (``"linear"``) that know nothing about the
forward model, and for 40 unknowns a quadratic that uses the translation
symmetry of Lorenz-96 (``"symmetric"``).

Step 3 uses Gauss-Newton/Levenberg-Marquardt on the emulator by default
(``"gn"``); ``"adam"`` is run for the best settings to show that the choice
does not matter.

Results are kept in one group per problem, with keys ``(emulator, n0,
extra_runs, inner, seed)``.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from lorenzderby.config import MultiProblemSettings
from lorenzderby.emulators import EMULATORS, make_emulator, minimise_emulated
from lorenzderby.experiments import common
from lorenzderby.plotting.style import INK
from lorenzderby.problems import CountedResidual, get_problem
from lorenzderby.tables import print_rows, write_csv
from lorenzderby.tuning import TargetLog, pick_best

NAME = "emulators"
KEY_FIELDS = {p: ("emulator", "n0", "extra_runs", "inner", "seed") for p in ("const", "grid")}
CHUNKSIZE = 2
LABELS = {
    "gp": "Emulator: Gaussian process",
    "linear": "Emulator: linear",
    "symmetric": "Emulator: symmetry-aware quadratic",
}
#: Marker and marker size of each emulator in the figures.
MARKERS = {"gp": ("s", 52), "linear": ("<", 62), "symmetric": ("P", 80)}

jobs = common.jobs
job_done = common.job_done


@dataclass(frozen=True)
class Settings(MultiProblemSettings):
    """Settings of the emulator experiment.

    Attributes:
        configs: For each problem, the settings tried: ``(emulator, n0,
            extra_runs, inner)``.
        max_rounds: Cap on the rounds of fitting and minimising.
        sigma_local: Spread, in whitened units, of the optional extra runs
            around the minimiser.
        window: Half-width of the forcing stencil of the symmetric emulator.
        adam_steps: Steps of the ``"adam"`` inner optimizer.
        adam_lr: Its learning rate.
    """

    configs: dict[str, tuple[tuple, ...]]
    max_rounds: int
    sigma_local: float
    window: int
    adam_steps: int
    adam_lr: float

    @classmethod
    def from_dict(cls, raw: dict) -> Settings:
        """Build the settings from the mapping read from YAML.

        Args:
            raw: The YAML mapping.

        Returns:
            The settings.
        """
        configs = common.read_configs(
            raw["settings"], ("emulator", "n0", "extra_runs", "inner"), (str, int, int, str)
        )
        return cls(
            **cls.common(raw),
            configs=configs,
            max_rounds=int(raw["max_rounds"]),
            sigma_local=float(raw["sigma_local"]),
            window=int(raw["symmetric_window"]),
            adam_steps=int(raw["adam"]["steps"]),
            adam_lr=float(raw["adam"]["learning_rate"]),
        )


def run_job(settings: Settings, job: tuple) -> list:
    """Run one emulate-then-optimise experiment.

    Args:
        settings: The experiment's settings.
        job: ``(problem, emulator, n0, extra_runs, inner, seed)``.

    Returns:
        One ``(problem, key, record)``. The record holds when each target was
        met and the estimate then, all runs made, the RMSE of every check with
        the runs spent by then, and the final estimate.
    """
    prob, name, n0, m, inner, seed = job
    S, P = settings, get_problem(prob)
    np.random.seed(seed)
    c = CountedResidual(P)
    sq2 = np.sqrt(2)

    def model(v):
        """Make one counted run and return the whitened residual."""
        return sq2 * c.raw(v)[: P.n_y]

    log, rmse, runs_at = TargetLog(S.targets, P.n), [], []
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = np.random.normal(0, 1, size=(n0, P.n))
        R = np.array([model(x) for x in X])
        emu, v = make_emulator(name, P, S.window), np.zeros(P.n)
        for _ in range(S.max_rounds):
            emu.fit(X, R)
            v_new = minimise_emulated(
                emu, [np.zeros(P.n), v], inner, P.n, adam_steps=S.adam_steps, adam_lr=S.adam_lr
            )
            if not np.all(np.isfinite(v_new)):
                v_new = v + S.sigma_local * np.random.normal(0, 1, size=P.n)
            v = v_new
            s = model(v)
            rmse.append(float(np.linalg.norm(s) / np.sqrt(P.n_y)))
            runs_at.append(c.runs)
            log.update(rmse[-1], c.runs, P.to_phi(v))
            if log.done:
                break
            X, R = np.r_[X, v[None]], np.r_[R, s[None]]
            if m:
                Xn = v + S.sigma_local * np.random.normal(0, 1, size=(m, P.n))
                X, R = np.r_[X, Xn], np.r_[R, np.array([model(x) for x in Xn])]
    rec = dict(
        hit_runs=log.runs,
        hit_phi=log.phi,
        total_runs=c.runs,
        rmse=np.array(rmse),
        runs_at=np.array(runs_at),
        phi_end=P.to_phi(v),
    )
    return [(prob, (name, n0, m, inner, seed), rec)]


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
        forcing error ``"err"`` and the RMSE of the first check ``"first"``.
    """
    out = common.summarise(settings, results, prob, cfg, target)
    out["first"] = np.array([results[prob][(*cfg, s)]["rmse"][0] for s in settings.seeds])
    return out


def best(
    settings: Settings, results: dict, prob: str, emulator: str, target: float, inner: str = "gn"
) -> dict | None:
    """Return the summary of an emulator at its tuned setting.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        emulator: Name of the emulator.
        target: Target RMSE.
        inner: Inner optimizer of the settings considered.

    Returns:
        The summary of the setting the tuning rule prefers, or ``None`` if
        the emulator was not run on that problem.
    """
    cands = [
        summarise(settings, results, prob, cfg, target)
        for cfg in settings.configs[prob]
        if cfg[0] == emulator and cfg[3] == inner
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
        ``(label, summary, colour)`` for each emulator run on the problem.
    """
    rows = [(LABELS[e], best(settings, results, prob, e, target), INK) for e in EMULATORS]
    return [r for r in rows if r[1] is not None]


def write_tables(settings: Settings, results: dict) -> None:
    """Write the summary table and the table of every setting; print the first.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
    """
    S = settings
    head = (
        "problem",
        "emulator",
        "inner_optimiser",
        "target_rmse",
        "n0",
        "extra_runs_per_round",
        "success_pct",
        "mean_runs",
        "p05_runs",
        "p95_runs",
        "median_first_check_rmse",
        "median_rms_err",
    )

    def row(prob, d, t):
        """Format the row of one setting."""
        e, n0, m, inner = d["cfg"]
        return (
            prob,
            e,
            inner,
            t,
            n0,
            m,
            *common.run_stats(d),
            f"{np.median(d['first']):.2f}",
            f"{np.nanmedian(d['err']):.2f}",
        )

    rows, full = [head], [head]
    for prob in S.problems:
        for e in EMULATORS:
            for t in S.targets:
                d = best(S, results, prob, e, t)
                if d is not None:
                    rows.append(row(prob, d, t))
        for cfg in S.configs[prob]:
            full += [row(prob, summarise(S, results, prob, cfg, t), t) for t in S.targets]
    write_csv(S.results_dir / "emulators_summary.csv", rows)
    path = write_csv(S.results_dir / "emulators_all_settings.csv", full)
    print_rows(rows)
    print("Adam instead of Gauss-Newton on the emulator, target RMSE 1 (same settings):")
    for prob in S.problems:
        for cfg in S.configs[prob]:
            if cfg[3] == "adam":
                a = summarise(S, results, prob, cfg, 1.0)
                g = summarise(S, results, prob, (*cfg[:3], "gn"), 1.0)
                print(
                    f"  {prob:5s} {cfg[0]:9s} n0={cfg[1]:<3d} Adam: {a['runs'].mean():.0f} runs, "
                    f"{100 * a['ok'].mean():.0f}%   Gauss-Newton: {g['runs'].mean():.0f} runs, "
                    f"{100 * g['ok'].mean():.0f}%"
                )
    print(f"(every setting: {path})")


def make_figure(settings: Settings, results: dict):
    """Draw the figure of the experiment.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.

    Returns:
        The path of the figure.
    """
    from lorenzderby.plotting import emulators as plot

    return plot.make_figure(settings, results)
