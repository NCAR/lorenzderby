"""Helpers shared by the experiments that run on both test problems.

Those experiments store one group of records per problem, keyed by a setting
followed by the seed, and keep their settings as ``{problem: [setting, ...]}``
in ``Settings.configs``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from lorenzderby.config import expand_grid
from lorenzderby.problems import get_problem
from lorenzderby.tuning import summarise_hits


def read_configs(
    raw_settings: dict, fields: Sequence[str], convert: Sequence[Callable[[Any], Any]]
) -> dict[str, tuple[tuple, ...]]:
    """Read the settings tried for each problem from a YAML mapping.

    Args:
        raw_settings: ``{problem: [block, ...]}``, with blocks as understood by
            :func:`lorenzderby.config.expand_grid`.
        fields: Names of the fields of one setting, in order.
        convert: One function per field that converts its YAML value.

    Returns:
        ``{problem: (setting, ...)}`` in the order of the YAML file.
    """
    return {
        prob: tuple(
            tuple(f(x) for f, x in zip(convert, cfg, strict=True))
            for cfg in expand_grid(blocks, fields)
        )
        for prob, blocks in raw_settings.items()
    }


def optional(convert: Callable[[Any], Any]) -> Callable[[Any], Any]:
    """Make a converter that passes ``None`` through.

    Args:
        convert: Converter for values that are not ``None``.

    Returns:
        The wrapped converter.
    """
    return lambda value: None if value is None else convert(value)


def jobs(settings) -> list[tuple]:
    """List every optimizer run of an experiment.

    Args:
        settings: The experiment's settings.

    Returns:
        The jobs ``(problem, *setting, seed)``.
    """
    return [
        (p, *cfg, s)
        for p in settings.problems
        for cfg in settings.configs[p]
        for s in settings.seeds
    ]


def job_done(settings, job: tuple, results: dict) -> bool:
    """Tell whether the record of a job is already stored.

    Args:
        settings: The experiment's settings.
        job: The job.
        results: The results collected so far.

    Returns:
        ``True`` if the job need not be run.
    """
    return tuple(job[1:]) in results[job[0]]


def summarise(
    settings, results: dict, prob: str, cfg: tuple, target: float, extra: Sequence[str] = ()
) -> dict:
    """Summarise the experiments of one setting for one target.

    Args:
        settings: The experiment's settings.
        results: The experiment's results.
        prob: Name of the problem.
        cfg: The setting.
        target: Target RMSE.
        extra: Record fields to add, one value per experiment.

    Returns:
        The setting ``"cfg"`` and, per experiment, ``"ok"``, ``"runs"``, the
        forcing error ``"err"`` and each field of ``extra``.
    """
    recs = [results[prob][(*cfg, s)] for s in settings.seeds]
    out = dict(
        cfg=cfg, **summarise_hits(recs, settings.target_index(target), get_problem(prob).truth)
    )
    for field in extra:
        out[field] = np.array([r[field] for r in recs])
    return out


def run_stats(d: dict) -> tuple[str, str, str, str]:
    """Format the columns every summary table shares.

    Args:
        d: Summary of a setting, with ``"ok"`` and ``"runs"``.

    Returns:
        Success rate in percent, mean runs, and the 5th and 95th percentile of
        the runs, as strings.
    """
    return (
        f"{100 * d['ok'].mean():.0f}",
        f"{d['runs'].mean():.0f}",
        f"{np.percentile(d['runs'], 5):.0f}",
        f"{np.percentile(d['runs'], 95):.0f}",
    )
