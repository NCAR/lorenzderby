"""Reading and normalising the YAML file that describes an experiment.

Every experiment is described by one YAML file (see the ``configs`` directory
of the repository). Its ``experiment`` entry names the experiment; the other
entries are that experiment's settings. The helpers here turn YAML values into
the tuples of numbers the experiments work with.

Numbers in scientific notation may be written with or without a decimal point
(``1e-4`` or ``1.0e-4``): YAML reads the first form as a string, and the
helpers convert it.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path | str) -> dict:
    """Read a YAML configuration file.

    Args:
        path: The file.

    Returns:
        Its contents as a dictionary.

    Raises:
        ValueError: If the file does not hold a mapping with an ``experiment``
            entry.
    """
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict) or "experiment" not in raw:
        raise ValueError(f"{path}: expected a mapping with an 'experiment' entry")
    return raw


def number(value: Any) -> float | int | None:
    """Convert a YAML scalar to a number, keeping ``None``.

    Args:
        value: A number, a string holding a number, or ``None``.

    Returns:
        ``None``, an ``int`` if the value is an integer, else a ``float``.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("expected a number, got a boolean")
    if isinstance(value, int):
        return value
    return float(value)


def floats(values: Iterable[Any]) -> tuple[float, ...]:
    """Convert a YAML list to a tuple of floats.

    Args:
        values: Numbers, or strings holding numbers.

    Returns:
        The values as floats.
    """
    return tuple(float(v) for v in values)


def ints(values: Any) -> tuple[int, ...]:
    """Convert a YAML list or range to a tuple of integers.

    Args:
        values: A list of integers, or a mapping ``{start, stop, step}`` read
            like Python's :class:`range` (``stop`` excluded, ``step`` 1 if
            omitted).

    Returns:
        The integers.
    """
    if isinstance(values, Mapping):
        return tuple(range(int(values["start"]), int(values["stop"]), int(values.get("step", 1))))
    return tuple(int(v) for v in values)


def optional_floats(values: Iterable[Any]) -> tuple[float | None, ...]:
    """Convert a YAML list to a tuple of floats in which ``null`` stays ``None``.

    Args:
        values: Numbers, strings holding numbers, or ``None``.

    Returns:
        The values as floats or ``None``.
    """
    return tuple(None if v is None else float(v) for v in values)


def as_list(value: Any) -> list:
    """Wrap a scalar in a list; return a list for any sequence.

    Args:
        value: A scalar or a sequence.

    Returns:
        ``list(value)`` for lists and tuples, else ``[value]``.
    """
    return list(value) if isinstance(value, list | tuple) else [value]


def expand_grid(blocks: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> list[tuple]:
    """Expand blocks of settings into the list of every combination.

    Each block maps field names to one value or a list of values. A block
    stands for the Cartesian product of its lists, taken with the first field
    varying slowest. Blocks are expanded in the order given, so the result has
    a fixed order.

    Args:
        blocks: The blocks.
        fields: Field names, in the order they appear in each combination.
            Every block must give every field.

    Returns:
        One tuple per combination.

    Example:
        >>> expand_grid([{"a": [1, 2], "b": "x"}, {"a": 3, "b": ["y", "z"]}], ("a", "b"))
        [(1, 'x'), (2, 'x'), (3, 'y'), (3, 'z')]
    """
    out: list[tuple] = []
    for block in blocks:
        missing = [f for f in fields if f not in block]
        if missing:
            raise KeyError(f"settings block {dict(block)} lacks {missing}")
        out.extend(itertools.product(*(as_list(block[f]) for f in fields)))
    return out


@dataclass(frozen=True)
class BaseSettings:
    """Settings shared by every experiment.

    Attributes:
        raw: The settings as read from YAML (JSON-compatible). This is what is
            stored with the results.
        n_experiments: Number of random experiments; seeds are ``0`` to
            ``n_experiments - 1``.
        targets: Target RMSEs (Eq. 36 of the paper), in increasing order.
        reliable: Share of experiments in which a setting must reach the target
            to be preferred by the tuning rule
            (:func:`lorenzderby.tuning.rank_key`).
        results_dir: Directory for results archives, tables and figures.
    """

    raw: dict
    n_experiments: int
    targets: tuple[float, ...]
    reliable: float
    results_dir: Path

    @staticmethod
    def common(raw: Mapping[str, Any]) -> dict:
        """Read the shared settings from a YAML mapping.

        Args:
            raw: The YAML mapping.

        Returns:
            Keyword arguments for the fields of :class:`BaseSettings`.
        """
        targets = floats(raw.get("targets", (1.0, 1.1, 1.2)))
        if list(targets) != sorted(targets):
            raise ValueError("targets must be in increasing order")
        return dict(
            raw=dict(raw),
            n_experiments=int(raw.get("n_experiments", 100)),
            targets=targets,
            reliable=float(raw.get("reliable", 0.9)),
            results_dir=Path(raw.get("results_dir", "results")),
        )

    def target_index(self, target: float) -> int:
        """Return the position of a target RMSE in :attr:`targets`.

        Args:
            target: One of the target RMSEs.

        Returns:
            Its index.
        """
        return self.targets.index(target)

    @property
    def seeds(self) -> range:
        """Seeds of the random experiments."""
        return range(self.n_experiments)


@dataclass(frozen=True)
class MultiProblemSettings(BaseSettings):
    """Settings shared by the experiments that run on both test problems.

    Attributes:
        problems: Names of the problems the experiment runs on.
        max_iterations: Iteration cap for each problem; the paper's code uses
            100 for one unknown and 150 for 40.
    """

    problems: tuple[str, ...]
    max_iterations: dict[str, int]

    @staticmethod
    def common(raw: Mapping[str, Any]) -> dict:
        """Read the shared settings from a YAML mapping.

        Args:
            raw: The YAML mapping.

        Returns:
            Keyword arguments for the fields of :class:`MultiProblemSettings`.
        """
        problems = tuple(raw.get("problems", ("const", "grid")))
        caps = raw.get("max_iterations", {"const": 100, "grid": 150})
        return dict(
            **BaseSettings.common(raw),
            problems=problems,
            max_iterations={p: int(caps[p]) for p in problems},
        )
