"""The two Lorenz-96 test problems of Gjini et al. (2026).

``"const"``
    Section 4.2 and Figure 5 of the paper: one unknown, the constant forcing
    of a 40-variable Lorenz-96 model (truth 8), estimated from 80 noisy
    time-averaged statistics (time mean and standard deviation of each state
    over 10 time units after 4 units of spin-up).

``"grid"``
    Section 4.3 and Figure 6: 40 unknowns, the forcing at each grid point
    (truth ``8 + 6 sin(4 pi l / 40)``), estimated from the same 80 statistics
    over 50 time units.

Both use the authors' forward model, data, prior and noise covariance,
unmodified (see :mod:`lorenzderby.reference`). The forward model perturbs its
initial condition with a fresh draw from NumPy's global random state on every
call, so it is a noisy function of the unknowns.

Optimizers work in the whitened unknowns ``v = B^-1/2 (phi - mu)``, in which
the prior is a standard normal and the regularised loss (Eq. 2 of the paper) is
``0.5 |R^-1/2 (G(phi(v)) - y)|^2 + 0.5 |v|^2``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from lorenzderby import reference

PROBLEM_NAMES = ("const", "grid")


@dataclass(frozen=True, eq=False)
class Problem:
    """One test problem: forward model, data, prior and truth.

    Attributes:
        name: ``"const"`` or ``"grid"``.
        label: Short description used in figure titles.
        n: Number of unknowns.
        forward: The authors' forward model ``G(phi, x0, dt, t_sim,
            ic_cov_sqrt)``, returning the 80 statistics of one noisy run.
        residual: The authors' residual ``r(v, x0, dt, t_sim, ic_cov_sqrt, y,
            r_sqrt_inv, mu, b_sqrt)``, equal to ``[R^-1/2 (G - y); v] /
            sqrt(2)`` for one noisy run.
        x0: Reference initial condition of the model, shape ``(40,)``.
        ic_cov_sqrt: Square root of the covariance of the initial-condition
            perturbation, shape ``(40, 40)``.
        dt: Time step of the RK4 integration.
        t_sim: Length of one model run in time units, spin-up included.
        spinup: Time units discarded before the statistics are taken.
        y: The data, shape ``(80,)``.
        R: Noise covariance of the data, shape ``(80, 80)``.
        mu: Prior mean, shape ``(n,)``.
        B: Prior covariance, shape ``(n, n)``, or the prior variance with shape
            ``(1,)`` for one unknown.
        r_sqrt_inv: ``R^-1/2``, shape ``(80, 80)``.
        b_sqrt: ``B^1/2``, shape ``(n, n)`` or ``(1,)``.
        truth: Forcing the data were generated with, shape ``(n,)``.
        max_iter: Iteration cap the paper's code uses for this problem.
    """

    name: str
    label: str
    n: int
    forward: Callable[..., np.ndarray]
    residual: Callable[..., np.ndarray]
    x0: np.ndarray
    ic_cov_sqrt: np.ndarray
    dt: float
    t_sim: int
    spinup: int
    y: np.ndarray
    R: np.ndarray
    mu: np.ndarray
    B: np.ndarray
    r_sqrt_inv: np.ndarray
    b_sqrt: np.ndarray
    truth: np.ndarray
    max_iter: int

    @property
    def args(self) -> tuple:
        """Arguments of the forward model after the forcing."""
        return (self.x0, self.dt, self.t_sim, self.ic_cov_sqrt)

    @property
    def n_y(self) -> int:
        """Number of data values."""
        return len(self.y)

    @property
    def n_x(self) -> int:
        """Number of model state variables."""
        return len(self.x0)

    def to_phi(self, v: np.ndarray) -> np.ndarray:
        """Map whitened unknowns to forcings.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The forcings ``B^1/2 v + mu``, shape ``(n,)``.
        """
        if self.n == 1:
            return self.b_sqrt * v + self.mu
        return self.b_sqrt @ v + self.mu

    def to_v(self, phi: np.ndarray) -> np.ndarray:
        """Map forcings to whitened unknowns.

        Args:
            phi: Forcings, shape ``(n,)``.

        Returns:
            The whitened unknowns ``B^-1/2 (phi - mu)``, shape ``(n,)``.
        """
        if self.n == 1:
            return (np.asarray(phi) - self.mu) / self.b_sqrt
        return np.linalg.solve(self.b_sqrt, phi - self.mu)

    def forcing(self, v: np.ndarray) -> np.ndarray:
        """Return the forcing at every grid point.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            Forcing of each of the 40 model variables, shape ``(40,)``.
        """
        if self.n == 1:
            return np.full(self.n_x, self.to_phi(v)[0])
        return self.to_phi(v)

    @property
    def forcing_jacobian(self) -> np.ndarray:
        """Derivative of the grid-point forcings with respect to ``v``, shape ``(40, n)``."""
        if self.n == 1:
            return np.full((self.n_x, 1), float(np.ravel(self.b_sqrt)[0]))
        return np.array(self.b_sqrt)

    def run(self, v: np.ndarray) -> np.ndarray:
        """Run the forward model once.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The 80 statistics of one noisy run.
        """
        return self.forward(self.to_phi(v), *self.args)

    def rmse_of(self, output: np.ndarray) -> float:
        """Return the RMSE (Eq. 36 of the paper) of a model output.

        Args:
            output: The 80 statistics of a model run.

        Returns:
            ``|R^-1/2 (y - output)| / sqrt(80)``.
        """
        return np.linalg.norm(self.r_sqrt_inv @ (self.y - output)) / np.sqrt(self.n_y)

    def rmse(self, v: np.ndarray) -> float:
        """Return the RMSE (Eq. 36) of one noisy forward run.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The RMSE of a fresh run at ``v``.
        """
        return self.rmse_of(self.run(v))

    def misfit(self, v: np.ndarray) -> float:
        """Return the data misfit of one noisy forward run.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            ``0.5 |R^-1/2 (G(phi(v)) - y)|^2`` for a fresh run at ``v``.
        """
        r = self.r_sqrt_inv @ (self.run(v) - self.y)
        return 0.5 * r @ r

    def rms_error(self, phi: np.ndarray) -> np.ndarray:
        """Return the root-mean-square error of forcing estimates.

        Args:
            phi: Forcing estimates, shape ``(..., n)``.

        Returns:
            RMS difference from the truth over the last axis.
        """
        return np.sqrt(np.mean((phi - self.truth) ** 2, axis=-1))


def _loadtxt(path) -> np.ndarray:
    """Read one comma-separated data file of the reference archive.

    Args:
        path: File to read.

    Returns:
        Its contents as an array.
    """
    return np.loadtxt(path, delimiter=",")


@lru_cache(maxsize=None)
def get_problem(name: str) -> Problem:
    """Build one of the two test problems from the reference code and data.

    The reference code is downloaded on first use. The result is cached, so
    each problem is built once per process.

    Args:
        name: ``"const"`` (one unknown) or ``"grid"`` (40 unknowns).

    Returns:
        The problem.

    Raises:
        ValueError: If ``name`` is not one of the two problems.
    """
    ref = reference.load()
    if name == "const":
        data = ref.root / "main" / "l96" / "const" / "data"
        model, label, t_sim, max_iter = ref.const_model, "1 unknown (Fig. 5)", 14, 100
        mu = np.array([_loadtxt(data / "mu.txt")])
        B = np.array([_loadtxt(data / "B.txt")])
        truth = np.array([8.0])
    elif name == "grid":
        data = ref.root / "main" / "l96" / "mp" / "data"
        model, label, t_sim, max_iter = ref.grid_model, "40 unknowns (Fig. 6)", 54, 150
        mu = _loadtxt(data / "mu.txt")
        B = _loadtxt(data / "B.txt")
        truth = 8 + 6 * np.sin(4 * np.pi * np.arange(40) / 40)
    else:
        raise ValueError(f"unknown problem {name!r}; choose from {PROBLEM_NAMES}")
    R = _loadtxt(data / "R.txt")
    return Problem(
        name=name,
        label=label,
        n=len(mu),
        forward=model.G,
        residual=model.r,
        x0=_loadtxt(data / "x0.txt"),
        ic_cov_sqrt=_loadtxt(data / "ic_cov_sqrt.txt"),
        dt=0.01,
        t_sim=t_sim,
        spinup=4,
        y=_loadtxt(data / "y.txt"),
        R=R,
        mu=mu,
        B=B,
        r_sqrt_inv=ref.eka.matrix_inv_sqrt(R),
        b_sqrt=ref.eka.matrix_sqrt(B),
        truth=truth,
        max_iter=max_iter,
    )


class CountedResidual:
    """The authors' residual function with a run counter and an RMSE log.

    Every call of the forward model made through this object is counted.
    :meth:`residual` also records the RMSE of the point it was called at, which
    costs nothing extra because the residual already contains the misfit.

    Attributes:
        problem: The test problem.
        runs: Forward runs made so far.
        trace: One ``(runs so far, RMSE, point)`` tuple per :meth:`residual`
            call.
        last: The point and residual of the latest :meth:`residual` call.
    """

    def __init__(self, problem: Problem):
        """Start counting for a problem.

        Args:
            problem: The test problem.
        """
        self.problem, self.runs, self.trace, self.last = problem, 0, [], (None, None)

    def raw(self, v: np.ndarray) -> np.ndarray:
        """Evaluate the authors' residual once, counting the run.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            ``[R^-1/2 (G - y); v] / sqrt(2)`` for a fresh run, shape
            ``(80 + n,)``.
        """
        P = self.problem
        self.runs += 1
        return P.residual(v, *P.args, P.y, P.r_sqrt_inv, P.mu, P.b_sqrt)

    def residual(self, v: np.ndarray) -> np.ndarray:
        """Evaluate the residual and log the RMSE of this point.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            The same as :meth:`raw`.
        """
        r = self.raw(v)
        n_y = self.problem.n_y
        self.trace.append(
            (self.runs, np.sqrt(2) * np.linalg.norm(r[:n_y]) / np.sqrt(n_y), np.array(v, float))
        )
        self.last = (np.array(v, float), r)
        return r

    def loss(self, v: np.ndarray) -> float:
        """Evaluate the regularised loss once, counting the run.

        Args:
            v: Whitened unknowns, shape ``(n,)``.

        Returns:
            ``0.5 |R^-1/2 (G - y)|^2 + 0.5 |v|^2`` for a fresh run.
        """
        r = self.raw(v)
        return r @ r

    def jac(self, v: np.ndarray, mode: str, h: float) -> np.ndarray:
        """Estimate the Jacobian of the residual by finite differences.

        Args:
            v: Point at which to differentiate, shape ``(n,)``.
            mode: ``"forward"`` (``n`` runs, reusing the residual just computed
                at ``v`` if there is one) or ``"central"`` (``2 n`` runs).
            h: Step in every whitened coordinate.

        Returns:
            The Jacobian, shape ``(80 + n, n)``.
        """
        P = self.problem
        J = np.empty((P.n_y + P.n, P.n))
        if mode == "forward":  # reuse the residual just computed at v
            r0 = self.last[1] if np.array_equal(v, self.last[0]) else self.raw(v)
        for j in range(P.n):
            e = np.zeros(P.n)
            e[j] = h
            J[:, j] = (
                (self.raw(v + e) - r0) / h
                if mode == "forward"
                else (self.raw(v + e) - self.raw(v - e)) / (2 * h)
            )
        return J
