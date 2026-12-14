"""Tangent-linear gradient of the misfit for the one-unknown problem.

The derivative of the trajectory with respect to the forcing is integrated
along with the trajectory, giving the exact derivative of the sampled misfit:
what forward-mode automatic differentiation of the 1400-step rollout would
return. Because the model is chaotic that derivative grows exponentially with
the length of the run and is of little use for optimisation; it is here as a
baseline.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from lorenzderby.problems import Problem


@njit
def _l96(phi, x):
    """Lorenz-96 tendency with a constant forcing.

    Args:
        phi: The forcing.
        x: Model state, shape ``(n,)``.

    Returns:
        The time derivative of the state, shape ``(n,)``.
    """
    n = len(x)
    out = np.zeros(n)
    for k in range(n):
        out[k] = -x[k] + (x[(k + 1) % n] - x[k - 2]) * x[k - 1] + phi
    return out


@njit
def _l96_tangent(x, dx):
    """Derivative with respect to the forcing of the Lorenz-96 tendency.

    Args:
        x: Model state, shape ``(n,)``.
        dx: Sensitivity of the state to the forcing, shape ``(n,)``.

    Returns:
        Sensitivity of the tendency to the forcing, shape ``(n,)``.
    """
    n = len(x)
    out = np.zeros(n)
    for k in range(n):
        out[k] = (
            -dx[k]
            + (dx[(k + 1) % n] - dx[k - 2]) * x[k - 1]
            + (x[(k + 1) % n] - x[k - 2]) * dx[k - 1]
            + 1.0
        )
    return out


@njit
def rk4_tangent(phi, x0, dt, T):
    """Integrate Lorenz-96 and its sensitivity to a constant forcing with RK4.

    Args:
        phi: The forcing.
        x0: Initial state, shape ``(n,)``.
        dt: Time step.
        T: Length of the integration in time units.

    Returns:
        The trajectory and its derivative with respect to the forcing, each of
        shape ``(int(T / dt) + 1, n)``.
    """
    n = int(T / dt) + 1
    X = np.empty((n, len(x0)))
    D = np.empty((n, len(x0)))
    X[0] = x0
    D[0] = 0.0
    for i in range(n - 1):
        x, d = X[i], D[i]
        k1 = _l96(phi, x)
        d1 = _l96_tangent(x, d)
        x2 = x + 0.5 * dt * k1
        k2 = _l96(phi, x2)
        d2 = _l96_tangent(x2, d + 0.5 * dt * d1)
        x3 = x + 0.5 * dt * k2
        k3 = _l96(phi, x3)
        d3 = _l96_tangent(x3, d + 0.5 * dt * d2)
        x4 = x + dt * k3
        k4 = _l96(phi, x4)
        d4 = _l96_tangent(x4, d + dt * d3)
        X[i + 1] = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        D[i + 1] = d + dt / 6.0 * (d1 + 2 * d2 + 2 * d3 + d4)
    return X, D


def misfit_gradient(problem: Problem, v: np.ndarray) -> np.ndarray:
    """Return the exact gradient of the misfit of one noisy run, one unknown.

    One tangent-linear run, with a fresh initial-condition perturbation drawn
    as the forward model draws it.

    Args:
        problem: The one-unknown problem.
        v: Whitened unknown, shape ``(1,)``.

    Returns:
        The derivative of the sampled misfit with respect to ``v``, shape
        ``(1,)``.
    """
    P = problem
    x_init = P.x0 + P.ic_cov_sqrt @ np.random.normal(0, 1, size=len(P.x0))
    X, D = rk4_tangent(float(P.to_phi(v)[0]), x_init, P.dt, P.t_sim)
    X, D = X[int(P.spinup / P.dt) :], D[int(P.spinup / P.dt) :]
    mean, std = X.mean(0), X.std(0, ddof=1)
    dmean = D.mean(0)
    dstd = ((X - mean) * (D - dmean)).sum(0) / (len(X) - 1) / std
    r = P.r_sqrt_inv @ (np.concatenate((mean, std)) - P.y)
    return np.atleast_1d(r @ (P.r_sqrt_inv @ np.concatenate((dmean, dstd))) * P.b_sqrt[0])
