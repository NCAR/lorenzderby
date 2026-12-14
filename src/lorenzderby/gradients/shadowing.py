"""Least-squares shadowing (LSS) sensitivities for Lorenz-96.

The tangent or adjoint gradient of a long-time statistic of a chaotic model
grows exponentially with the averaging time. Least-squares shadowing (Wang, Hu
and Blonigan, J. Comput. Phys. 2014) replaces the initial-value tangent
problem by a least-squares problem: among all tangent solutions along the
trajectory it picks the one that stays bounded, the shadowing direction,

    minimise  sum_i |v_i|^2 + alpha^2 sum_i eta_i^2
    subject to (v_{i+1} - v_i) / dt = A_i (v_i + v_{i+1}) / 2 + df/dp + eta_i f_i,

where ``A_i`` is the model Jacobian at the midpoint of step ``i`` and ``eta``
is a time dilation. The sensitivity of a time average ``<J>`` is then
``<dJ/dx . v + eta (J - <J>)>``.

The constraint system is solved here through its Schur complement, a
block-tridiagonal matrix factorised with a banded Cholesky. One factorisation
gives either the whole Jacobian of the statistics (one back-substitution per
parameter, :meth:`LSS.jacobian`) or the gradient of a scalar (one
back-substitution, :meth:`LSS.gradient`).

LSS assumes the flow is chaotic everywhere (uniformly hyperbolic). Where part
of the grid is forced too weakly to be chaotic, the shadowing direction is not
well defined and the result is unreliable.
"""

from __future__ import annotations

import numpy as np
from numba import njit
from scipy.linalg import cho_solve_banded, cholesky_banded

from lorenzderby import reference
from lorenzderby.problems import Problem

#: Weight of the time dilation, as in Wang et al. (2014).
ALPHA = 10.0


@njit(cache=True)
def _assemble(Xm, F, dt, alpha):
    """Assemble the lower band of the Schur complement of the LSS constraints.

    The Schur complement is ``S = B B^T + F F^T / alpha^2``, built from the
    four non-zeros per row of the Lorenz-96 Jacobian. Block ``i`` of the
    constraint matrix ``B`` is ``[E_i, G_i]`` with ``E = -I/dt - A/2`` and
    ``G = I/dt - A/2``, so ``S_ii = 2I/dt^2 + A_i A_i^T / 2 + f_i f_i^T /
    alpha^2`` and ``S_(i+1)i = -I/dt^2 + (A_i^T - A_(i+1)) / (2 dt) + A_(i+1)
    A_i^T / 4``.

    Args:
        Xm: Midpoint states of the ``m`` steps, shape ``(m, n)``.
        F: Finite-difference tendencies of the steps, shape ``(m, n)``.
        dt: Time step.
        alpha: Weight of the time dilation.

    Returns:
        The lower band of ``S`` in the layout of
        :func:`scipy.linalg.cholesky_banded`, shape ``(2 n, m n)``.
    """
    m, n = Xm.shape
    ab = np.zeros((2 * n, m * n))
    A, Ap = np.zeros((n, n)), np.zeros((n, n))
    D, L = np.empty((n, n)), np.empty((n, n))
    for i in range(m):
        x = Xm[i]
        for j in range(n):
            for k in range(n):
                Ap[j, k] = A[j, k]
                A[j, k] = 0.0
        for j in range(n):
            A[j, j] = -1.0
            A[j, (j + 1) % n] = x[j - 1]
            A[j, j - 2] = -x[j - 1]
            A[j, j - 1] = x[(j + 1) % n] - x[j - 2]
        for j in range(n):
            for k in range(n):
                D[j, k] = F[i, j] * F[i, k] / alpha ** 2
                L[j, k] = (Ap[k, j] - A[j, k]) / (2 * dt)
            D[j, j] += 2.0 / dt ** 2
            L[j, j] -= 1.0 / dt ** 2
        for j in range(n):
            for c in (j, (j + 1) % n, (j - 2) % n, (j - 1) % n):      # non-zeros of row j
                a = A[j, c]
                for k in (c, (c - 1) % n, (c + 2) % n, (c + 1) % n):  # rows with a non-zero in c
                    D[j, k] += 0.5 * a * A[k, c]
                    L[j, k] += 0.25 * a * Ap[k, c]
        for c in range(n):
            for r in range(c, n):
                ab[r - c, i * n + c] = D[r, c]
        if i > 0:
            for c in range(n):
                for r in range(n):
                    ab[n + r - c, (i - 1) * n + c] = L[r, c]
    return ab


def _roll(q: np.ndarray, k: int) -> np.ndarray:
    """Shift an array by ``k`` grid points around the ring (axis 1).

    Args:
        q: Array with the grid along axis 1.
        k: Shift.

    Returns:
        The shifted array.
    """
    return np.roll(q, k, axis=1)


def jacobian_product(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Apply the Lorenz-96 Jacobian at ``x`` to ``z`` along axis 1.

    Args:
        x: Model states, shape ``(m, n)`` or ``(m, n, 1)``.
        z: Vectors to multiply, broadcastable against ``x``.

    Returns:
        The products, with the shape of ``z``.
    """
    return (-z + _roll(x, 1) * (_roll(z, -1) - _roll(z, 2))
            + (_roll(x, -1) - _roll(x, 2)) * _roll(z, 1))


def jacobian_transpose_product(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Apply the transpose of the Lorenz-96 Jacobian at ``x`` to ``w`` along axis 1.

    Args:
        x: Model states, shape ``(m, n)`` or ``(m, n, 1)``.
        w: Vectors to multiply, broadcastable against ``x``.

    Returns:
        The products, with the shape of ``w``.
    """
    return (-w + _roll(x, 2) * _roll(w, 1) - _roll(x, -1) * _roll(w, -2)
            + (_roll(x, -2) - _roll(x, 1)) * _roll(w, -1))


class LSS:
    """Shadowing sensitivities of the time mean and standard deviation of every state.

    The statistics are those of one trajectory ``W`` of the Lorenz-96 model.
    Building the object assembles and factorises the Schur complement, which
    is most of the cost.

    Attributes:
        m: Number of time steps.
        n: Number of state variables.
        dt: Time step.
        alpha: Weight of the time dilation.
        mean: Time mean of each state over the step midpoints, shape ``(n,)``.
        std: Standard deviation of each state, shape ``(n,)``.
    """

    def __init__(self, W: np.ndarray, dt: float, alpha: float = ALPHA):
        """Factorise the shadowing problem of a trajectory.

        Args:
            W: The trajectory, shape ``(m + 1, n)``.
            dt: Time step between its rows.
            alpha: Weight of the time dilation.
        """
        self.m, self.n, self.dt, self.alpha = len(W) - 1, W.shape[1], dt, alpha
        self.Xm = np.ascontiguousarray(0.5 * (W[1:] + W[:-1]))
        self.F = np.ascontiguousarray((W[1:] - W[:-1]) / dt)
        self.chol = cholesky_banded(_assemble(self.Xm, self.F, dt, alpha), lower=True,
                                    overwrite_ab=True, check_finite=False)
        self.mean, self.m2 = self.Xm.mean(0), (self.Xm ** 2).mean(0)
        self.std = np.sqrt(self.m2 - self.mean ** 2)

    def _solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve with the factorised Schur complement.

        Args:
            rhs: Right-hand side(s), first axis of length ``m n``.

        Returns:
            The solution(s), with the shape of ``rhs``.
        """
        return cho_solve_banded((self.chol, True), rhs, check_finite=False)

    def jacobian(self, b_par: np.ndarray) -> np.ndarray:
        """Return the Jacobian of the statistics with respect to parameters.

        One back-substitution per parameter (tangent mode).

        Args:
            b_par: Derivative of the model tendency with respect to the
                parameters, constant in time, shape ``(n, p)``.

        Returns:
            ``d[mean; std] / d(parameters)``, shape ``(2 n, p)``.
        """
        m, n, x = self.m, self.n, self.Xm[:, :, None]
        w = self._solve(np.tile(b_par, (m, 1))).reshape(m, n, -1)
        Atw = jacobian_transpose_product(x, w)
        v = np.zeros((m + 1, n, w.shape[2]))
        v[:-1] += -w / self.dt - 0.5 * Atw                                # E_i^T w_i
        v[1:] += w / self.dt - 0.5 * Atw                                  # G_i^T w_i
        eta = -np.einsum("ik,ikp->ip", self.F, w) / self.alpha ** 2
        vm = 0.5 * (v[1:] + v[:-1])
        dmean = vm.mean(0) + (eta.T @ (self.Xm - self.mean)).T / m
        dm2 = (np.einsum("ik,ikp->kp", 2 * self.Xm, vm) / m
               + (eta.T @ (self.Xm ** 2 - self.m2)).T / m)
        return np.r_[dmean, (dm2 - 2 * self.mean[:, None] * dmean) / (2 * self.std[:, None])]

    def gradient(self, a: np.ndarray, b_par: np.ndarray) -> np.ndarray:
        """Return the gradient of a scalar function of the statistics.

        One back-substitution in all (adjoint mode).

        Args:
            a: Derivative of the scalar with respect to ``[mean; std]``, shape
                ``(2 n,)``.
            b_par: Derivative of the model tendency with respect to the
                parameters, constant in time, shape ``(n, p)``.

        Returns:
            The gradient with respect to the parameters, shape ``(p,)``.
        """
        m, n = self.m, self.n
        p_m2 = a[n:] / (2 * self.std)
        p_mean = a[:n] - a[n:] * self.mean / self.std
        q = (p_mean[None] + 2 * self.Xm * p_m2[None]) / m
        r = ((self.Xm - self.mean) @ p_mean + (self.Xm ** 2 - self.m2) @ p_m2) / m
        z = np.zeros((m + 1, n))
        z[:-1] += 0.5 * q
        z[1:] += 0.5 * q
        c = ((z[1:] - z[:-1]) / self.dt - 0.5 * jacobian_product(self.Xm, z[:-1] + z[1:])
             - self.F * (r / self.alpha ** 2)[:, None])                  # E z_i + G z_(i+1) - ...
        return b_par.T @ self._solve(c.reshape(-1)).reshape(m, n).sum(0)


def run_model(problem: Problem, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run the forward model once, keeping the trajectory.

    The run is the one the authors' forward model makes: the same integrator
    and the same draw of the initial-condition perturbation.

    Args:
        problem: The test problem.
        v: Whitened unknowns, shape ``(n,)``.

    Returns:
        The trajectory after spin-up, shape ``(steps + 1, 40)``, and the
        whitened residual of its statistics ``R^-1/2 (G - y)``, shape
        ``(80,)``.
    """
    P = problem
    rk4 = reference.load().grid_model.runge_kutta_v     # the integrator with a vector forcing
    x_init = P.x0 + P.ic_cov_sqrt @ np.random.normal(0, 1, size=len(P.x0))
    W = rk4(P.forcing(v), x_init, P.dt, P.t_sim)[int(P.spinup / P.dt):]
    return W, P.r_sqrt_inv @ (np.r_[W.mean(0), W.std(0, ddof=1)] - P.y)
