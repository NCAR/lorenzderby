"""One iteration of TEKI, ETKI, IEKF and UKI in physical variables.

The paper's code works in whitened variables, which mix grid points; here the
updates are written for the forcings themselves, which is what makes distance
around the ring meaningful and lets the sample covariances be localized or
pooled (:mod:`lorenzderby.ensemble.covariance`). The updates do not depend on
that choice of variables: with the plain sample covariance each step is the
paper's method.

Notation: ``g = [G(phi); phi]`` stacks the model output and the forcings,
``z = [y; mu]`` the data and the prior mean, ``Sigma = blockdiag(R, B)`` their
error covariances, and ``C`` is the (structured) sample covariance of ``g``.

TEKI
    ``phi_j <- phi_j + C_phi,g (C + Sigma)^-1 (z + eta_j - g_j)`` with
    ``eta_j ~ N(0, Sigma)``.

ETKI
    The paper's transform acts on the ensemble's own deviations, so it cannot
    take a tapered or pooled ``C``. Its gain form can (as in the gain-form
    ensemble transform Kalman filter of Bishop et al. 2017): with ``D`` the
    deviations of ``g`` from the ensemble mean and ``S = Sigma^-1/2 C
    Sigma^-1/2 + I`` (symmetric roots), ``mean <- mean + C_phi,g (C +
    Sigma)^-1 (z - mean of g)`` and ``deviations <- D_phi - C_phi,g
    Sigma^-1/2 S^-1/2 (S^1/2 + I)^-1 Sigma^-1/2 D``. With the sample
    covariance this is the paper's symmetric transform exactly. A second
    form, :func:`etki_local_step`, computes a separate transform for each
    grid point from nearby data (local analysis, as in the local ensemble
    transform Kalman filter of Hunt et al. 2007).

IEKF
    Chada et al. (2021) with ``alpha = 1``, as in the paper: ``H = C_G,phi
    C_phi,phi^-1``, ``K = B H^T (H B H^T + R)^-1``, ``mu_j = mu + sqrt(2)
    B^1/2 xi_j`` and ``phi_j <- mu_j + K (y + sqrt(2) R^1/2 eps_j - G(phi_j)
    - H (mu_j - phi_j))``. Structure enters through the covariances that
    define ``H``.

UKI
    Mean ``m`` and covariance ``P``; sigma points ``m`` and ``m +- sqrt(n) L
    q_k`` with ``L L^T = P``. The paper uses all ``n`` columns (``q_k`` unit
    vectors, ``2 n + 1`` runs per iteration). Here ``r <= n`` random
    orthonormal directions ``q_k`` are drawn each iteration and the
    covariances are scaled by ``n / r``, so the ensemble size is ``2 r + 1``;
    with ``r = n`` this is the paper's UKI.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lorenzderby.ensemble.covariance import (
    about_overall_mean,
    ensemble_covariance,
    gaspari_cohn,
    structured,
)
from lorenzderby.problems import Problem


@dataclass(frozen=True, eq=False)
class EnsembleContext:
    """Matrices of a problem that the ensemble steps share.

    Attributes:
        problem: The test problem (40 unknowns).
        n: Number of grid points, equal to the number of unknowns.
        sigma: ``blockdiag(R, B)``, shape ``(3 n, 3 n)``.
        sigma_sqrt: ``blockdiag(chol(R), B^1/2)``, used to draw noise.
        sigma_isqrt: Symmetric ``Sigma^-1/2``.
        r_sqrt: Lower Cholesky factor of ``R``.
        z: ``[y; mu]``, shape ``(3 n,)``.
    """

    problem: Problem
    n: int
    sigma: np.ndarray
    sigma_sqrt: np.ndarray
    sigma_isqrt: np.ndarray
    r_sqrt: np.ndarray
    z: np.ndarray

    @property
    def n_g(self) -> int:
        """Length of ``g = [time mean; standard deviation; forcing]``."""
        return 3 * self.n


def make_context(problem: Problem) -> EnsembleContext:
    """Build the shared matrices of the ensemble steps for a problem.

    Args:
        problem: The 40-unknown problem.

    Returns:
        The context.
    """
    n = problem.n
    n_g = 3 * n
    sigma = np.zeros((n_g, n_g))
    sigma[:2 * n, :2 * n], sigma[2 * n:, 2 * n:] = problem.R, problem.B
    sigma_sqrt = np.zeros((n_g, n_g))
    r_sqrt = np.linalg.cholesky(problem.R)
    sigma_sqrt[:2 * n, :2 * n], sigma_sqrt[2 * n:, 2 * n:] = r_sqrt, problem.b_sqrt
    w, V = np.linalg.eigh(sigma)
    return EnsembleContext(problem=problem, n=n, sigma=sigma, sigma_sqrt=sigma_sqrt,
                           sigma_isqrt=(V / np.sqrt(w)) @ V.T, r_sqrt=r_sqrt,
                           z=np.r_[problem.y, problem.mu])


def model_runs(ctx: EnsembleContext, points: np.ndarray) -> np.ndarray:
    """Run the forward model at every column of ``points``.

    Args:
        ctx: The ensemble context.
        points: Forcings, shape ``(n, members)``.

    Returns:
        ``[G(phi); phi]`` for every member, shape ``(3 n, members)``.
    """
    P = ctx.problem
    return np.vstack([np.array([P.forward(points[:, j], *P.args)
                                for j in range(points.shape[1])]).T, points])


def teki_step(ctx: EnsembleContext, phi: np.ndarray, variant: str, taper: np.ndarray | None
              ) -> tuple[np.ndarray, np.ndarray]:
    """Take one TEKI iteration.

    Args:
        ctx: The ensemble context.
        phi: The ensemble of forcings, shape ``(n, members)``.
        variant: Covariance structure, one of
            :data:`lorenzderby.ensemble.covariance.VARIANTS`.
        taper: Localization taper, or ``None``.

    Returns:
        The new ensemble and its mean, the current estimate.
    """
    n = ctx.n
    g = model_runs(ctx, phi)
    C = ensemble_covariance(g, variant, taper, n)
    eta = ctx.sigma_sqrt @ np.random.normal(0, 1, size=g.shape)
    phi = phi + C[2 * n:] @ np.linalg.solve(C + ctx.sigma, ctx.z[:, None] + eta - g)
    return phi, phi.mean(1)


def iekf_step(ctx: EnsembleContext, phi: np.ndarray, variant: str, taper: np.ndarray | None
              ) -> tuple[np.ndarray, np.ndarray]:
    """Take one IEKF iteration.

    Args:
        ctx: The ensemble context.
        phi: The ensemble of forcings, shape ``(n, members)``.
        variant: Covariance structure, one of
            :data:`lorenzderby.ensemble.covariance.VARIANTS`.
        taper: Localization taper, or ``None``.

    Returns:
        The new ensemble and its mean, the current estimate.
    """
    P, n = ctx.problem, ctx.n
    ne = phi.shape[1]
    g = model_runs(ctx, phi)
    C = ensemble_covariance(g, variant, taper, n)
    H = np.linalg.solve(C[2 * n:, 2 * n:], C[2 * n:, :2 * n]).T
    mu_j = P.mu[:, None] + np.sqrt(2) * P.b_sqrt @ np.random.normal(0, 1, size=(n, ne))
    A = (P.y[:, None] + np.sqrt(2) * ctx.r_sqrt @ np.random.normal(0, 1, size=(2 * n, ne))
         - g[:2 * n] - H @ (mu_j - phi))
    phi = mu_j + P.B @ H.T @ np.linalg.solve(H @ P.B @ H.T + P.R, A)
    return phi, phi.mean(1)


def uki_step(ctx: EnsembleContext, state: tuple[np.ndarray, np.ndarray], variant: str,
             taper: np.ndarray | None, r: int
             ) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Take one UKI iteration with ``r`` random sigma-point pairs.

    The covariance ``C`` is taken about the central run. The mean is updated
    with the gain ``K = C_phi,g (C + Sigma)^-1`` and the covariance by ``P <-
    C_pp - K C_gp - C_pg K^T + K (C + Sigma) K^T``, which equals the paper's
    update when ``K`` is the gain of ``C``. For ``"pooled-total"`` only the
    gain uses the deviations from the overall mean.

    Args:
        ctx: The ensemble context.
        state: Mean ``m``, shape ``(n,)``, and covariance ``P``, shape
            ``(n, n)``.
        variant: Covariance structure, one of
            :data:`lorenzderby.ensemble.covariance.VARIANTS`.
        taper: Localization taper, or ``None``.
        r: Number of sigma-point pairs, at most ``n``; the iteration makes
            ``2 r + 1`` runs.

    Returns:
        The new ``(m, P)`` and the new mean, the current estimate.
    """
    n = ctx.n
    m, P = state
    try:
        L = np.linalg.cholesky(P)
    except np.linalg.LinAlgError:              # rank-deficient P (plain, r < n)
        w, V = np.linalg.eigh(P)
        L = V * np.sqrt(np.clip(w, 0, None))
    S = L if r == n else L @ np.linalg.qr(np.random.normal(0, 1, size=(n, r)))[0]
    S = np.sqrt(n) * S
    g = model_runs(ctx, np.concatenate([m[:, None], m[:, None] + S, m[:, None] - S], axis=1))
    C = structured(g[:, 1:] - g[:, :1], 2 * r, variant, taper, n)
    C_gain = C
    if variant == "pooled-total":
        C_gain = structured(about_overall_mean(g, n), 2 * r + 1 - 1 / n, variant, taper, n)
    K = np.linalg.solve(C_gain + ctx.sigma, C_gain[:, 2 * n:]).T
    m = m + K @ (ctx.z - g[:, 0])
    P = C[2 * n:, 2 * n:] - K @ C[:, 2 * n:] - C[2 * n:] @ K.T + K @ (C + ctx.sigma) @ K.T
    return (m, 0.5 * (P + P.T)), m


def etki_step(ctx: EnsembleContext, phi: np.ndarray, variant: str, taper: np.ndarray | None
              ) -> tuple[np.ndarray, np.ndarray]:
    """Take one ETKI iteration in gain form.

    With the plain sample covariance this is the paper's symmetric transform
    exactly; unlike the transform it accepts a tapered or pooled covariance.
    For ``"pooled-total"`` and one member there are no deviations: the single
    run is updated with a gain estimated from the differences between its
    grid points.

    Args:
        ctx: The ensemble context.
        phi: The ensemble of forcings, shape ``(n, members)``.
        variant: Covariance structure, one of
            :data:`lorenzderby.ensemble.covariance.VARIANTS`.
        taper: Localization taper, or ``None``.

    Returns:
        The new ensemble and its mean, the current estimate.
    """
    n = ctx.n
    g = model_runs(ctx, phi)
    gbar = g.mean(1)
    D = g - gbar[:, None]
    C = ensemble_covariance(g, variant, taper, n)
    m = phi.mean(1) + C[2 * n:] @ np.linalg.solve(C + ctx.sigma, ctx.z - gbar)
    w, V = np.linalg.eigh(ctx.sigma_isqrt @ C @ ctx.sigma_isqrt + np.eye(ctx.n_g))
    s = np.sqrt(np.clip(w, 1.0, None))
    M = ctx.sigma_isqrt @ (V / (s * (s + 1))) @ V.T @ ctx.sigma_isqrt
    phi = m[:, None] + D[2 * n:] - C[2 * n:] @ (M @ D)
    return phi, m


def local_domains(ctx: EnsembleContext, c: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Set up the local analysis of :func:`etki_local_step`.

    Args:
        ctx: The ensemble context.
        c: Half-width of the Gaspari-Cohn taper in grid points.

    Returns:
        For each grid point, the indices of the entries of ``g`` within the
        taper's support and the tapered inverse of their block of ``Sigma``.
    """
    n = ctx.n
    loc = np.tile(np.arange(n), 3)
    out = []
    for point in range(n):
        d = np.abs(loc - point)
        wgt = gaspari_cohn(np.minimum(d, n - d).astype(float), c)
        idx = np.nonzero(wgt > 0)[0]
        sq = np.sqrt(wgt[idx])
        out.append((idx, sq[:, None] * np.linalg.inv(ctx.sigma[np.ix_(idx, idx)]) * sq[None, :]))
    return out


def etki_local_step(ctx: EnsembleContext, phi: np.ndarray,
                    domains: list[tuple[np.ndarray, np.ndarray]]
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Take one ETKI iteration with a local analysis at each grid point.

    The forcing at each grid point gets its own ensemble transform, computed
    from the data and prior terms near that grid point, with their error
    covariance block inverted and weighted by the taper.

    Args:
        ctx: The ensemble context.
        phi: The ensemble of forcings, shape ``(n, members)``.
        domains: The local domains from :func:`local_domains`.

    Returns:
        The new ensemble and its mean, the current estimate.
    """
    n = ctx.n
    ne = phi.shape[1]
    g = model_runs(ctx, phi)
    gbar = g.mean(1)
    D = (g - gbar[:, None]) / np.sqrt(ne - 1)
    new = np.empty_like(phi)
    for point, (idx, s_inv) in enumerate(domains):
        A = D[idx].T @ s_inv
        w, V = np.linalg.eigh(np.eye(ne) + A @ D[idx])
        w = np.clip(w, 1.0, None)
        T = (V / w) @ V.T @ (A @ (ctx.z[idx] - gbar[idx]))[:, None] + np.sqrt(ne - 1) * (
            V / np.sqrt(w)) @ V.T
        new[point] = phi[point].mean() + D[2 * n + point] @ T
    return new, new.mean(1)
