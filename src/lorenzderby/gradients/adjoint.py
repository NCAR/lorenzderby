"""Discrete-adjoint gradient of the misfit for the 40-unknown problem.

A reverse sweep through the RK4 integration gives the exact gradient of the
sampled misfit with respect to the forcing at every grid point: what
backpropagation through the 5400-step rollout would return. As for the tangent
gradient, chaos makes it grow exponentially with the length of the run; it is
here as a baseline.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numba import njit

from lorenzderby import reference
from lorenzderby.problems import Problem


@njit
def _jac_t(x, w):
    """Apply the transpose of the Lorenz-96 Jacobian at ``x`` to ``w``.

    Args:
        x: Model state, shape ``(n,)``.
        w: Vector to multiply, shape ``(n,)``.

    Returns:
        The product, shape ``(n,)``.
    """
    n = len(x)
    out = np.empty(n)
    for j in range(n):
        out[j] = (
            -w[j]
            + w[j - 1] * x[j - 2]
            - w[(j + 2) % n] * x[(j + 1) % n]
            + w[(j + 1) % n] * (x[(j + 2) % n] - x[j - 1])
        )
    return out


@lru_cache(maxsize=1)
def _adjoint_sweep():
    """Compile the reverse sweep against the reference model's tendency.

    Returns:
        A compiled function ``sweep(phi, X, dt, i0, c_mean, c_std, mean)``
        that returns the gradient with respect to the forcing of a loss whose
        derivative with respect to ``X[i]``, ``i >= i0``, is ``c_mean + c_std *
        (X[i] - mean)``, for the RK4 trajectory ``X``.
    """
    lorenz = reference.load().grid_model.lorenz

    @njit
    def sweep(phi, X, dt, i0, c_mean, c_std, mean):
        """Run the reverse sweep; see :func:`_adjoint_sweep`."""
        n = X.shape[0]
        lam = c_mean + c_std * (X[n - 1] - mean)
        g = np.zeros(X.shape[1])
        for i in range(n - 2, -1, -1):
            x = X[i]
            x2 = x + 0.5 * dt * lorenz(phi, x)
            x3 = x + 0.5 * dt * lorenz(phi, x2)
            x4 = x + dt * lorenz(phi, x3)
            k4 = dt / 6.0 * lam
            b4 = _jac_t(x4, k4)
            k3 = dt / 3.0 * lam + dt * b4
            b3 = _jac_t(x3, k3)
            k2 = dt / 3.0 * lam + 0.5 * dt * b3
            b2 = _jac_t(x2, k2)
            k1 = dt / 6.0 * lam + 0.5 * dt * b2
            g += k1 + k2 + k3 + k4
            lam = lam + _jac_t(x, k1) + b2 + b3 + b4
            if i >= i0:
                lam += c_mean + c_std * (X[i] - mean)
        return g

    return sweep


def misfit_gradient(
    problem: Problem, v: np.ndarray, x_init: np.ndarray | None = None
) -> np.ndarray:
    """Return the exact gradient of the misfit of one noisy run, 40 unknowns.

    One forward run and one reverse sweep, about three forward runs of
    computing.

    Args:
        problem: The 40-unknown problem.
        v: Whitened unknowns, shape ``(40,)``.
        x_init: Initial state of the run. By default the reference initial
            condition with a fresh perturbation, drawn as the forward model
            draws it.

    Returns:
        The gradient of the sampled misfit with respect to ``v``, shape
        ``(40,)``.
    """
    P = problem
    n = P.n_x
    if x_init is None:
        x_init = P.x0 + P.ic_cov_sqrt @ np.random.normal(0, 1, size=n)
    phi = P.to_phi(v)
    X = reference.load().grid_model.runge_kutta_v(phi, x_init, P.dt, P.t_sim)
    i0 = int(P.spinup / P.dt)
    W = X[i0:]
    mean, std = W.mean(0), W.std(0, ddof=1)
    a = P.r_sqrt_inv.T @ (P.r_sqrt_inv @ (np.concatenate((mean, std)) - P.y))
    g_phi = _adjoint_sweep()(phi, X, P.dt, i0, a[:n] / len(W), a[n:] / ((len(W) - 1) * std), mean)
    return P.b_sqrt.T @ g_phi
