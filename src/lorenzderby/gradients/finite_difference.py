"""Finite-difference gradients of a noisy scalar loss.

Each evaluation of the loss runs the forward model with fresh
initial-condition noise, so a difference over a narrow step measures that
noise and not the large-scale shape of the loss. The step is therefore a
tuning parameter, and wide steps work best.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from lorenzderby.problems import Problem

Loss = Callable[[np.ndarray], float]


def central_difference(problem: Problem, v: np.ndarray, h: float) -> np.ndarray:
    """Differentiate the misfit of the one-unknown problem by central differences.

    Costs two forward runs.

    Args:
        problem: The one-unknown problem.
        v: Whitened unknown, shape ``(1,)``.
        h: Half-width of the stencil in units of the forcing.

    Returns:
        The derivative of the misfit with respect to ``v``, shape ``(1,)``.
    """
    hv = h / problem.b_sqrt[0]
    return np.atleast_1d((problem.misfit(v + hv) - problem.misfit(v - hv)) / (2 * hv))


def coordinate_gradient(loss: Loss, v: np.ndarray, h: float) -> np.ndarray:
    """Differentiate a loss by central differences in every coordinate.

    Costs ``2 n`` evaluations of the loss for ``n`` unknowns.

    Args:
        loss: The (noisy) loss.
        v: Point at which to differentiate, shape ``(n,)``.
        h: Step in every coordinate.

    Returns:
        The gradient estimate, shape ``(n,)``.
    """
    n = len(v)
    g = np.empty(n)
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        g[j] = (loss(v + e) - loss(v - e)) / (2 * h)
    return g


def random_direction_gradient(loss: Loss, v: np.ndarray, h: float, k: int,
                              transform: np.ndarray | None = None) -> np.ndarray:
    """Estimate a gradient from central differences along random sign vectors.

    This is simultaneous-perturbation stochastic approximation (SPSA): for
    each of ``k`` random vectors ``d`` of plus and minus ones the loss is
    differenced along ``d``, and the results are averaged,
    ``g = mean[(L(v + h u) - L(v - h u)) / (2 h) d]`` with ``u = d``. Costs
    ``2 k`` evaluations of the loss whatever the number of unknowns.

    With a ``transform`` matrix ``T`` the perturbations are ``u = T d``, and
    the result estimates ``T`` times the gradient. With ``T = H^-1/2`` for a
    Hessian ``H`` this is the gradient in coordinates in which ``H`` is the
    identity.

    Args:
        loss: The (noisy) loss.
        v: Point at which to differentiate, shape ``(n,)``.
        h: Step along each direction.
        k: Number of random directions.
        transform: Optional matrix applied to the directions, shape ``(n, n)``.

    Returns:
        The gradient estimate, shape ``(n,)``.
    """
    n = len(v)
    g = np.zeros(n)
    for _ in range(k):
        d = np.random.choice((-1.0, 1.0), size=n)
        u = d if transform is None else transform @ d
        g += (loss(v + h * u) - loss(v - h * u)) / (2 * h) * d
    return g / k
