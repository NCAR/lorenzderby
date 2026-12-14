"""The experiments, each described by a YAML file.

=================  ==========================================================
``fig5``           Figure 5 of the paper (one unknown) with SGD-style
                   optimizers added
``fig6``           Figure 6 of the paper (40 unknowns) with SGD-style
                   optimizers added
``lm_wide_step``   Levenberg-Marquardt with a wide finite-difference step
``precond_sgd``    SGD preconditioned with a frozen Gauss-Newton Hessian
``emulators``      Emulate the statistics, then optimise the emulator
``lbfgs``          L-BFGS with and without a line search
``shadowing``      Optimizers driven by least-squares shadowing gradients
``eki_speedups``   Ensemble methods with localized and pooled covariances
=================  ==========================================================

Every experiment module provides the same functions: ``Settings.from_dict``
(settings from the YAML mapping), ``jobs`` and ``run_job`` (the optimizer runs),
``write_tables`` and ``make_figure``. :func:`run_experiment` drives them.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

from lorenzderby import store
from lorenzderby.config import load_yaml
from lorenzderby.runner import run_jobs

EXPERIMENTS = (
    "fig5",
    "fig6",
    "lm_wide_step",
    "precond_sgd",
    "emulators",
    "lbfgs",
    "shadowing",
    "eki_speedups",
)


def get_experiment(name: str) -> ModuleType:
    """Return the module of an experiment.

    Args:
        name: One of :data:`EXPERIMENTS`.

    Returns:
        The experiment's module.

    Raises:
        ValueError: If there is no experiment of that name.
    """
    if name not in EXPERIMENTS:
        raise ValueError(f"unknown experiment {name!r}; choose from {EXPERIMENTS}")
    return importlib.import_module(f"lorenzderby.experiments.{name}")


def load_settings(config: Path | str | dict) -> tuple[ModuleType, Any]:
    """Read the settings of an experiment.

    Args:
        config: Path of a YAML file, or the mapping read from one.

    Returns:
        The experiment's module and its settings object.
    """
    raw = config if isinstance(config, dict) else load_yaml(config)
    module = get_experiment(raw["experiment"])
    return module, module.Settings.from_dict(raw)


def load_results(name: str, results_dir: Path | str) -> tuple[Any, store.Results]:
    """Read the stored results of an experiment and the settings they were run with.

    Args:
        name: One of :data:`EXPERIMENTS`.
        results_dir: The results directory.

    Returns:
        The settings object and the results as ``{group: {key: record}}``.

    Raises:
        FileNotFoundError: If the experiment has not been run yet.
    """
    path = store.results_path(results_dir, name)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run the {name!r} experiment first (lorenzderby run "
            f"configs/{name}.yaml)"
        )
    meta, results = store.load_results(path)
    return get_experiment(name).Settings.from_dict(meta["settings"]), results


def _run_job(context: tuple[str, dict], job: tuple) -> list:
    """Run one job of an experiment in a worker process.

    Args:
        context: The experiment's name and its settings as read from YAML.
        job: The job.

    Returns:
        The ``(group, key, record)`` tuples the job produced.
    """
    name, raw = context
    module = get_experiment(name)
    return module.run_job(_settings_cache(module, raw), job)


_SETTINGS: dict[str, Any] = {}


def _settings_cache(module: ModuleType, raw: dict) -> Any:
    """Build the settings object once per process.

    Args:
        module: The experiment's module.
        raw: The settings as read from YAML.

    Returns:
        The settings object.
    """
    if module.NAME not in _SETTINGS:
        _SETTINGS[module.NAME] = module.Settings.from_dict(raw)
    return _SETTINGS[module.NAME]


def run_experiment(
    config: Path | str | dict,
    *,
    n_proc: int | None = None,
    run: bool = True,
    rerun: bool = False,
    tables: bool = True,
    figure: bool = True,
) -> store.Results:
    """Run an experiment: the optimizer runs, then its tables and figure.

    Runs whose records are already in the results archive are not repeated, so
    an interrupted experiment continues where it stopped.

    Args:
        config: Path of the experiment's YAML file, or the mapping read from
            one.
        n_proc: Number of processes; all cores by default.
        run: Make the optimizer runs that are missing. With ``False`` only
            tables and figure are produced, from what is stored.
        rerun: Ignore stored results and repeat every run.
        tables: Write and print the summary tables.
        figure: Draw the figure.

    Returns:
        The results as ``{group: {key: record}}``.
    """
    module, settings = load_settings(config)
    path = store.results_path(settings.results_dir, module.NAME)
    results: store.Results = {group: {} for group in module.KEY_FIELDS}
    if path.exists() and not rerun:
        results.update(store.load_results(path)[1])

    def save() -> None:
        """Write the results collected so far."""
        store.save_results(path, module.NAME, settings.raw, results, module.KEY_FIELDS)

    def keep(produced: list) -> None:
        """File the records of a finished job."""
        for group, key, record in produced:
            results[group][key] = record

    if run:
        _SETTINGS.pop(module.NAME, None)
        if hasattr(module, "prepare"):
            module.prepare(settings)
        todo = [job for job in module.jobs(settings) if not module.job_done(settings, job, results)]
        run_jobs(
            _run_job,
            (module.NAME, settings.raw),
            todo,
            keep,
            n_proc=n_proc,
            chunksize=getattr(module, "CHUNKSIZE", 1),
            label=f"{module.NAME} runs",
            save=save,
        )
        if todo or not path.exists():
            save()
    if tables:
        module.write_tables(settings, results)
    if figure:
        module.make_figure(settings, results)
    return results
