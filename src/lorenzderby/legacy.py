"""One-off conversion of the original pickle caches to results archives.

The experiments were first written as stand-alone scripts that cached their
runs in pickle files. This module converts those caches to the documented
archive format of :mod:`lorenzderby.store`, so that results computed with the
scripts keep their value. It is not needed for anything computed with this
package.

Only convert pickle files you produced yourself: unpickling a file can run
arbitrary code.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from lorenzderby import store
from lorenzderby.config import load_yaml
from lorenzderby.experiments import get_experiment

#: Experiment name -> pickle file of the original script.
LEGACY_FILES = {
    "fig5": "raw_runs.pkl",
    "fig6": "fig6_raw_runs.pkl",
    "lm_wide_step": "lm_wide_step_runs.pkl",
    "precond_sgd": "precond_sgd_runs.pkl",
    "emulators": "emulator_runs.pkl",
    "lbfgs": "lbfgs_runs.pkl",
    "shadowing": "lss_runs.pkl",
    "eki_speedups": "eki_speedups_runs.pkl",
}
LEGACY_CHECK = "lss_check.pkl"


def _hits(hit: Mapping, targets: Sequence[float], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert a ``{target: (runs, estimate)}`` mapping to arrays.

    Args:
        hit: The targets a run met, with the runs spent and the estimate then.
        targets: All target RMSEs.
        n: Number of unknowns.

    Returns:
        Runs and estimates for every target, ``nan`` where it was not met.
    """
    runs, phi = np.full(len(targets), np.nan), np.full((len(targets), n), np.nan)
    for i, t in enumerate(targets):
        if t in hit:
            runs[i], phi[i] = hit[t][0], hit[t][1]
    return runs, phi


def _hit_estimates(hit: Mapping, targets: Sequence[float], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert a ``{target: estimate}`` mapping to arrays.

    Args:
        hit: The targets a run met, with the estimate then.
        targets: All target RMSEs.
        n: Number of unknowns.

    Returns:
        Whether each target was met, and the estimates (``nan`` where not).
    """
    met, phi = np.zeros(len(targets), bool), np.full((len(targets), n), np.nan)
    for i, t in enumerate(targets):
        if t in hit:
            met[i], phi[i] = True, hit[t]
    return met, phi


def _fig5(old: dict, settings) -> store.Results:
    """Convert the cache of ``replicate_fig5_sgd.py``.

    Args:
        old: The unpickled cache.
        settings: Settings of the ``fig5`` experiment.

    Returns:
        The results in the new layout.
    """
    eki = {}
    for (method, target, seed), rows in old["eki"].items():
        for ne, runs, reached, phi in rows:
            eki[(method, target, int(ne), seed)] = dict(
                runs=float(runs), reached=bool(reached), phi=float(phi)
            )
    lm = {
        (seed,): dict(
            phi0=float(r["phi0"]), phi=float(r["phi"]), nfev=int(r["nfev"]), rmse=float(r["rmse"])
        )
        for seed, r in old["lm"].items()
    }
    grad = {
        key: dict(phi=r["phi"], rmse=r["rmse"], diverged=bool(r["diverged"]))
        for key, r in old["grad"].items()
    }
    return {"eki": eki, "lm": lm, "grad": grad}


def _fig6(old: dict, settings) -> store.Results:
    """Convert the cache of ``replicate_fig6_sgd.py``.

    Args:
        old: The unpickled cache.
        settings: Settings of the ``fig6`` experiment.

    Returns:
        The results in the new layout.
    """
    n = 40
    eki = {}
    for (method, seed), rows in old["eki"].items():
        for r in rows:
            eki[(method, int(r["ne"]), seed)] = dict(rmse=r["rmse"], phi=r["phi"])
    lm = {
        (seed,): dict(
            phi=r["phi"], nfev=int(r["nfev"]), rmse=float(r["rmse"]), moved=float(r["moved"])
        )
        for seed, r in old["lm"].items()
    }
    grad = {}
    for key, r in old["grad"].items():
        hit, hit_phi = _hit_estimates(r["at_hit"], settings.targets, n)
        grad[key] = dict(
            rmse=r["rmse"], hit=hit, hit_phi=hit_phi, last=r["last"], diverged=bool(r["diverged"])
        )
    return {"eki": eki, "lm": lm, "grad": grad}


def _by_problem(fields: Sequence[str]) -> Callable:
    """Make a converter for caches keyed ``(problem, *setting, seed)``.

    Args:
        fields: Record fields copied unchanged, besides the hits.

    Returns:
        A converter that files each record under its problem, turning the
        ``hit`` mapping into ``hit_runs`` and ``hit_phi``.
    """

    def convert(old: dict, settings) -> store.Results:
        """Convert a cache keyed by problem; see :func:`_by_problem`."""
        out: store.Results = {"const": {}, "grid": {}}
        for (prob, *key), r in old.items():
            n = 1 if prob == "const" else 40
            hit_runs, hit_phi = _hits(r["hit"], settings.targets, n)
            rec = dict(hit_runs=hit_runs, hit_phi=hit_phi)
            for f in fields:
                value = r[f]
                rec[f] = value.item() if isinstance(value, np.generic) else value
            out[prob][tuple(key)] = rec
        return out

    return convert


def _eki_speedups(old: dict, settings) -> store.Results:
    """Convert the cache of ``eki_speedups.py``.

    Args:
        old: The unpickled cache.
        settings: Settings of the ``eki_speedups`` experiment.

    Returns:
        The results in the new layout.
    """
    out = {}
    for key, r in old.items():
        key = key if len(key) == 5 else ("TEKI", *key)  # oldest caches held TEKI only
        hit, hit_phi = _hit_estimates(r["hit"], settings.targets, 40)
        out[key] = dict(
            rmse=r["rmse"],
            hit=hit,
            hit_phi=hit_phi,
            diverged=bool(r["diverged"]),
            phi_end=r["phi_end"],
        )
    return {"grid": out}


CONVERTERS: dict[str, Callable] = {
    "fig5": _fig5,
    "fig6": _fig6,
    "lm_wide_step": _by_problem(("total_runs", "final_rmse", "phi_end", "moved")),
    "precond_sgd": _by_problem(("total_runs", "diverged", "rmse", "runs_at", "phi_end")),
    "emulators": _by_problem(("total_runs", "rmse", "runs_at", "phi_end")),
    "lbfgs": _by_problem(("total_runs", "end", "rmse", "runs_at", "phi_end")),
    "shadowing": _by_problem(("total_runs", "n_adj", "n_tan", "diverged", "rmse", "phi_end")),
    "eki_speedups": _eki_speedups,
}


def convert(name: str, results_dir: Path | str, configs_dir: Path | str) -> Path | None:
    """Convert the pickle cache of one experiment to a results archive.

    Args:
        name: Name of the experiment.
        results_dir: Directory holding the pickle; the archive is written
            there too.
        configs_dir: Directory holding the experiment's YAML file, whose
            settings are stored with the results. They must be the settings
            the cache was computed with.

    Returns:
        The path of the archive, or ``None`` if there is no pickle to convert.
    """
    results_dir = Path(results_dir)
    source = results_dir / LEGACY_FILES[name]
    if not source.exists():
        return None
    module = get_experiment(name)
    settings = module.Settings.from_dict(load_yaml(Path(configs_dir) / f"{name}.yaml"))
    with open(source, "rb") as fh:
        old = pickle.load(fh)
    results = CONVERTERS[name](old, settings)
    path = store.save_results(
        store.results_path(results_dir, name), name, settings.raw, results, module.KEY_FIELDS
    )
    if name == "shadowing" and (results_dir / LEGACY_CHECK).exists():
        with open(results_dir / LEGACY_CHECK, "rb") as fh:
            check = pickle.load(fh)
        (results_dir / "shadowing_check.json").write_text(json.dumps(check, indent=1) + "\n")
    return path


def convert_all(results_dir: Path | str, configs_dir: Path | str) -> list[Path]:
    """Convert every pickle cache found in a results directory.

    Args:
        results_dir: Directory holding the pickles.
        configs_dir: Directory holding the experiments' YAML files.

    Returns:
        The archives written.
    """
    written = []
    for name in LEGACY_FILES:
        path = convert(name, results_dir, configs_dir)
        if path is not None:
            print(f"{LEGACY_FILES[name]} -> {path.name}")
            written.append(path)
    return written
