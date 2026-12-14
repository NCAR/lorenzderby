"""Emulators of the forward model's statistics.

Instead of differentiating the chaotic forward model, a smooth emulator of its
statistics is fitted to a set of forward runs and the emulated loss is
minimised with the emulator's exact gradient. Emulator evaluations are free;
only forward runs cost anything.

Every emulator has the same interface: ``fit(X, S)`` on inputs ``X`` (whitened
unknowns, shape ``(runs, n)``) and whitened residuals ``S = R^-1/2 (G - y)``
(shape ``(runs, 80)``); ``s(v)`` predicts the whitened residual at ``v`` and
``jac(v)`` its exact Jacobian.

``"gp"``
    Gaussian process on the whitened residuals with kernel constant + linear +
    squared-exponential, one set of hyperparameters shared by all outputs,
    fitted by maximum marginal likelihood. Knows nothing about the model.

``"linear"``
    The same without the squared-exponential part (Bayesian linear
    regression). Knows nothing about the model.

``"symmetric"``
    For the 40-unknown problem only. Uses the translation symmetry of
    Lorenz-96: the time mean and standard deviation at grid point ``l`` are
    one quadratic function of the forcing at ``l - w .. l + w``, shared by all
    grid points, so each forward run supplies 40 training samples.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize

from lorenzderby.optimizers.first_order import Optimizer
from lorenzderby.problems import Problem

EMULATORS = ("gp", "linear", "symmetric")


class GPEmulator:
    """Gaussian-process emulator of the whitened residuals.

    Attributes:
        rbf: Whether the kernel has a squared-exponential part.
        theta: Log of the hyperparameters: constant, linear and
            squared-exponential variances, length scale, noise variance.
        fitted: Whether :meth:`fit` has been called; refits start from the
            previous hyperparameters and take fewer optimizer iterations.
    """

    def __init__(self, rbf: bool = True):
        """Set up an unfitted emulator.

        Args:
            rbf: Include the squared-exponential part of the kernel. Without
                it the emulator is Bayesian linear regression.
        """
        self.rbf = rbf
        self.theta = np.log([10.0, 0.5, 5.0, 7.0, 0.6])  # c0, c_lin, c_rbf, length, noise
        self.fitted = False

    def _K(self, th: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Evaluate the kernel between two sets of inputs.

        Args:
            th: Log hyperparameters.
            A: Inputs, shape ``(a, n)``.
            B: Inputs, shape ``(b, n)``.

        Returns:
            The kernel matrix, shape ``(a, b)``.
        """
        c0, cl, cf, ell, _ = np.exp(th)
        K = c0 + cl * A @ B.T
        if self.rbf:
            d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2 * A @ B.T
            K = K + cf * np.exp(-0.5 * d2 / ell**2)
        return K

    def _nll(self, th: np.ndarray) -> float:
        """Evaluate the negative log marginal likelihood of the training data.

        Args:
            th: Log hyperparameters.

        Returns:
            The negative log marginal likelihood, up to a constant.
        """
        K = self._K(th, self.X, self.X) + np.exp(th[-1]) * np.eye(len(self.X))
        try:
            c = cho_factor(K, lower=True)
        except np.linalg.LinAlgError:
            return 1e12
        return (
            0.5 * (self.S * cho_solve(c, self.S)).sum()
            + self.S.shape[1] * np.log(np.diag(c[0])).sum()
        )

    def fit(self, X: np.ndarray, S: np.ndarray) -> None:
        """Fit the hyperparameters and condition on the training data.

        Args:
            X: Training inputs, shape ``(runs, n)``.
            S: Whitened residuals of those runs, shape ``(runs, 80)``.
        """
        self.X, self.S = X, S
        bounds = [(-6, 8), (-6, 8), (-6, 8), (-1, 4), (-4, 3)]
        r = minimize(
            self._nll,
            self.theta,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=15 if self.fitted else 40),
        )
        self.theta, self.fitted = r.x, True
        K = self._K(self.theta, X, X) + np.exp(self.theta[-1]) * np.eye(len(X))
        self.alpha = cho_solve(cho_factor(K, lower=True), S)

    def s(self, v: np.ndarray) -> np.ndarray:
        """Predict the whitened residual.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The predicted residual, shape ``(80,)``.
        """
        return (self._K(self.theta, v[None], self.X) @ self.alpha)[0]

    def jac(self, v: np.ndarray) -> np.ndarray:
        """Return the Jacobian of the predicted residual.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The Jacobian, shape ``(80, n)``.
        """
        _, cl, cf, ell, _ = np.exp(self.theta)
        dk = cl * self.X
        if self.rbf:
            diff = v[None] - self.X
            dk = dk - (cf * np.exp(-0.5 * (diff**2).sum(1) / ell**2) / ell**2)[:, None] * diff
        return self.alpha.T @ dk


class SymmetricEmulator:
    """Quadratic emulator shared by all grid points.

    One quadratic function of the forcing stencil around a grid point gives
    the time mean and standard deviation at that grid point, for every grid
    point.

    Attributes:
        problem: The 40-unknown problem.
        n: Number of grid points.
        m: Width of the forcing stencil, ``2 w + 1``.
        ridge: Weight of the ridge penalty on the regression coefficients.
    """

    def __init__(self, problem: Problem, w: int = 4, ridge: float = 1e-2):
        """Set up an unfitted emulator.

        Args:
            problem: The 40-unknown problem.
            w: Half-width of the forcing stencil in grid points.
            ridge: Weight of the ridge penalty on the regression coefficients.
        """
        self.problem, self.n, self.m, self.ridge = problem, problem.n, 2 * w + 1, ridge
        self.idx = (np.arange(problem.n)[:, None] + np.arange(-w, w + 1)[None]) % problem.n
        self.iu = np.triu_indices(self.m)
        self.R_sqrt = np.linalg.inv(problem.r_sqrt_inv)

    def _features(self, Z: np.ndarray) -> np.ndarray:
        """Build the quadratic features of forcing stencils.

        Args:
            Z: Scaled forcing stencils, shape ``(samples, m)``.

        Returns:
            Constant, linear and quadratic features, shape ``(samples, 1 + m +
            m (m + 1) / 2)``.
        """
        return np.concatenate([np.ones((len(Z), 1)), Z, Z[:, self.iu[0]] * Z[:, self.iu[1]]], 1)

    def _z(self, v: np.ndarray) -> np.ndarray:
        """Return the scaled forcing stencil of every grid point.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The stencils, shape ``(n, m)``.
        """
        P = self.problem
        return ((P.b_sqrt @ v + P.mu)[self.idx] - 8.0) / 3.0

    def fit(self, X: np.ndarray, S: np.ndarray) -> None:
        """Fit the shared quadratic by ridge regression.

        Args:
            X: Training inputs, shape ``(runs, n)``.
            S: Whitened residuals of those runs, shape ``(runs, 80)``.
        """
        G = S @ self.R_sqrt.T + self.problem.y  # raw statistics
        Z = np.concatenate([self._z(x) for x in X])
        T = np.stack([G[:, : self.n].ravel(), G[:, self.n :].ravel()], 1)
        F = self._features(Z)
        p = F.shape[1]
        self.W = np.linalg.lstsq(
            np.r_[F, self.ridge * np.eye(p)], np.r_[T, np.zeros((p, 2))], rcond=None
        )[0]
        # symmetric matrices of the quadratic part, for the gradient
        self.C = np.zeros((2, self.m, self.m))
        for o in range(2):
            self.C[o][self.iu] = self.W[1 + self.m :, o]
            self.C[o] = self.C[o] + self.C[o].T

    def s(self, v: np.ndarray) -> np.ndarray:
        """Predict the whitened residual.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The predicted residual, shape ``(80,)``.
        """
        P = self.problem
        out = self._features(self._z(v)) @ self.W
        return P.r_sqrt_inv @ (np.r_[out[:, 0], out[:, 1]] - P.y)

    def jac(self, v: np.ndarray) -> np.ndarray:
        """Return the Jacobian of the predicted residual.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The Jacobian, shape ``(80, n)``.
        """
        P = self.problem
        Z = self._z(v)
        Jg = np.zeros((2 * self.n, self.n))
        rows = np.arange(self.n)[:, None]
        for o in range(2):
            Jg[o * self.n + rows, self.idx] = (self.W[1 : 1 + self.m, o] + Z @ self.C[o]) / 3.0
        return P.r_sqrt_inv @ Jg @ P.b_sqrt


def make_emulator(name: str, problem: Problem, window: int = 4):
    """Create an unfitted emulator.

    Args:
        name: ``"gp"``, ``"linear"`` or ``"symmetric"``.
        problem: The test problem (``"symmetric"`` needs the 40-unknown one).
        window: Half-width of the forcing stencil of the symmetric emulator.

    Returns:
        The emulator.
    """
    if name == "symmetric":
        return SymmetricEmulator(problem, w=window)
    return GPEmulator(rbf=(name == "gp"))


def emulated_loss(emu, v: np.ndarray) -> float:
    """Evaluate the regularised loss on an emulator.

    Args:
        emu: A fitted emulator.
        v: Whitened unknowns, shape ``(n,)``.

    Returns:
        ``0.5 (|s(v)|^2 + |v|^2)``.
    """
    s = emu.s(v)
    return 0.5 * (s @ s + v @ v)


def minimise_emulated(
    emu,
    starts: Sequence[np.ndarray],
    inner: str,
    n: int,
    adam_steps: int = 3000,
    adam_lr: float = 0.05,
) -> np.ndarray:
    """Minimise the emulated loss.

    Args:
        emu: A fitted emulator.
        starts: Starting points, each of shape ``(n,)``.
        inner: ``"gn"`` for Levenberg-Marquardt from every start, keeping the
            best result, or ``"adam"`` for Adam from the start with the lowest
            emulated loss.
        n: Number of unknowns.
        adam_steps: Number of Adam steps.
        adam_lr: Adam's learning rate.

    Returns:
        The minimiser found, shape ``(n,)``.
    """
    if inner == "gn":
        best = None
        for v0 in starts:
            r = least_squares(
                lambda v: np.r_[emu.s(v), v],
                v0,
                method="lm",
                max_nfev=200,
                jac=lambda v: np.r_[emu.jac(v), np.eye(n)],
            )
            if best is None or r.cost < best.cost:
                best = r
        return best.x
    v = min(starts, key=lambda x: emulated_loss(emu, x)).copy()
    opt = Optimizer("Adam", adam_lr)  # adds the prior gradient itself
    for _ in range(adam_steps):
        v = opt.step(v, emu.jac(v).T @ emu.s(v))
    return v
