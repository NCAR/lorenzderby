"""The tuning rule and the bookkeeping of target RMSEs.

Every method has settings to tune (an ensemble size, a learning rate, a
finite-difference step). The paper picks the setting with the fewest forward
runs on average, counting a failed experiment at the iteration cap. That
assumes failing is expensive; for methods whose failed runs are cheap it would
select settings that almost never reach the target. The rule used throughout
this package is therefore:

1. a setting must reach the target in at least a given share of experiments
   (``reliable``, 90% by default), if any setting does;
2. otherwise the setting with the highest success rate is taken;
3. ties are broken by the fewest forward runs on average, with experiments
   that miss the target counting their full cost.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np


def rank_key(summary: dict, reliable: float) -> tuple[bool, float, float]:
    """Return the sort key of the tuning rule for one setting.

    Args:
        summary: Summary of a setting with entries ``"ok"`` (whether each
            experiment reached the target) and ``"runs"`` (forward runs of
            each experiment).
        reliable: Success rate a tuned setting should reach.

    Returns:
        A tuple that sorts reliable settings first, then higher success rates,
        then fewer mean runs.
    """
    ok = summary["ok"].mean()
    return (ok < reliable, -min(ok, reliable), summary["runs"].mean())


def pick_best(candidates: Iterable[dict], reliable: float) -> dict | None:
    """Choose the setting the tuning rule prefers.

    Args:
        candidates: Summaries of the settings tried (see :func:`rank_key`).
        reliable: Success rate a tuned setting should reach.

    Returns:
        The preferred summary, the first one in case of a tie, or ``None`` if
        there are no candidates.
    """
    candidates = list(candidates)
    if not candidates:
        return None
    return min(candidates, key=lambda d: rank_key(d, reliable))


def is_reliable(summary: dict, reliable: float) -> bool:
    """Tell whether a setting reaches the target often enough.

    Args:
        summary: Summary of a setting with an ``"ok"`` entry.
        reliable: Required success rate.

    Returns:
        ``True`` if the success rate is at least ``reliable``.
    """
    return bool(summary["ok"].mean() >= reliable)


class TargetLog:
    """Records when an optimizer run first meets each target RMSE.

    Targets are met in order from the laxest to the strictest. For each one
    the log keeps the number of forward runs spent and the forcing estimate at
    that moment.

    Attributes:
        targets: The target RMSEs, in increasing order.
        runs: Forward runs spent when each target was first met (``nan`` if it
            has not been met), shape ``(len(targets),)``.
        phi: Forcing estimate when each target was first met (``nan`` if it has
            not been met), shape ``(len(targets), n)``.
    """

    def __init__(self, targets: Sequence[float], n: int):
        """Start a log.

        Args:
            targets: The target RMSEs, in increasing order.
            n: Number of unknowns.
        """
        self.targets = tuple(targets)
        self._pending = list(self.targets[::-1])
        self.runs = np.full(len(self.targets), np.nan)
        self.phi = np.full((len(self.targets), n), np.nan)

    def update(self, rmse: float, runs: float, phi: np.ndarray) -> None:
        """Record the targets that an RMSE check has just met.

        Args:
            rmse: RMSE of the current estimate.
            runs: Forward runs (or iterations) spent so far.
            phi: The current forcing estimate, shape ``(n,)``.
        """
        while self._pending and rmse < self._pending[0]:
            i = self.targets.index(self._pending.pop(0))
            self.runs[i] = runs
            self.phi[i] = phi

    @property
    def done(self) -> bool:
        """Whether every target has been met."""
        return not self._pending

    @property
    def hit(self) -> np.ndarray:
        """Whether each target has been met, shape ``(len(targets),)``."""
        return np.isfinite(self.runs)


def hits_from_trace(
    targets: Sequence[float],
    runs: np.ndarray,
    rmse: np.ndarray,
    phi_at: Callable[[int], np.ndarray],
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Find when a logged sequence of RMSE checks first met each target.

    Args:
        targets: The target RMSEs.
        runs: Forward runs spent at each check.
        rmse: RMSE at each check.
        phi_at: Function returning the forcing estimate of check ``i``.
        n: Number of unknowns.

    Returns:
        Forward runs when each target was first met and the forcing estimate
        then; ``nan`` where a target was never met. Shapes ``(len(targets),)``
        and ``(len(targets), n)``.
    """
    hit_runs = np.full(len(targets), np.nan)
    hit_phi = np.full((len(targets), n), np.nan)
    for i, t in enumerate(targets):
        k = np.nonzero(rmse < t)[0]
        if len(k):
            hit_runs[i] = int(runs[k[0]])
            hit_phi[i] = phi_at(k[0])
    return hit_runs, hit_phi


def summarise_hits(records: Sequence[dict[str, Any]], index: int, truth: np.ndarray) -> dict:
    """Summarise the experiments of one setting for one target.

    Works on records with entries ``"hit_runs"`` and ``"hit_phi"`` (as kept by
    :class:`TargetLog`), ``"total_runs"`` and ``"phi_end"``.

    Args:
        records: The record of each experiment.
        index: Position of the target in the experiment's list of targets.
        truth: True forcing, shape ``(n,)``.

    Returns:
        A dictionary with, for each experiment, ``"ok"`` (target reached),
        ``"runs"`` (forward runs to the target, or all runs made if it was
        missed) and ``"err"`` (RMS error of the forcing estimate at that
        point).
    """
    ok = np.array([bool(np.isfinite(r["hit_runs"][index])) for r in records])
    runs = np.array(
        [r["hit_runs"][index] if o else r["total_runs"] for r, o in zip(records, ok, strict=True)],
        float,
    )
    phi = np.array(
        [r["hit_phi"][index] if o else r["phi_end"] for r, o in zip(records, ok, strict=True)]
    )
    return dict(ok=ok, runs=runs, err=np.sqrt(np.mean((phi - truth) ** 2, axis=-1)))
