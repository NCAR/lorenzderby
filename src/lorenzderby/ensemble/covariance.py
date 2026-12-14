"""Structured sample covariances for fields on a ring of grid points.

The vectors treated here stack several fields defined on the same ring of
``n`` grid points, for example ``[time mean; standard deviation; forcing]``
with ``3 n`` entries. Two ways of giving a sample covariance of such vectors
more structure than a small ensemble can supply:

localization
    The sample covariance is multiplied entry by entry by a taper that falls
    from one at zero distance around the ring to zero beyond a cut-off
    (covariance localization, as in ensemble weather forecasting).

pooling
    The covariance is assumed to depend only on the separation of the two
    grid points, as it must if the model treats every grid point alike, and
    is averaged over all ``n`` rotations of the ring. Each ensemble member
    then supplies ``n`` samples of the local response.

Variants are named ``"plain"`` (neither), ``"localized"``, ``"pooled"`` and
``"pooled-total"``; the last takes deviations from the mean over members and
grid points, so that differences between grid points count as samples too. A
taper may be combined with any of them.
"""

from __future__ import annotations

import numpy as np

VARIANTS = ("plain", "localized", "pooled", "pooled-total")


def gaspari_cohn(d: np.ndarray, c: float) -> np.ndarray:
    """Evaluate the fifth-order taper of Gaspari and Cohn (1999).

    Args:
        d: Distances.
        c: Half-width of the taper; it is 1 at distance 0 and 0 beyond ``2 c``.

    Returns:
        The taper at each distance, with the shape of ``d``.
    """
    r, out = np.abs(d) / c, np.zeros(np.shape(d))
    a, b = r <= 1, (r > 1) & (r < 2)
    out[a] = -0.25 * r[a] ** 5 + 0.5 * r[a] ** 4 + 0.625 * r[a] ** 3 - 5 / 3 * r[a] ** 2 + 1
    out[b] = (
        r[b] ** 5 / 12
        - 0.5 * r[b] ** 4
        + 0.625 * r[b] ** 3
        + 5 / 3 * r[b] ** 2
        - 5 * r[b]
        + 4
        - 2 / (3 * r[b])
    )
    return out


def ring_distance(n: int, fields: int = 3) -> np.ndarray:
    """Return the distance around the ring between the entries of stacked fields.

    Args:
        n: Number of grid points on the ring.
        fields: Number of stacked fields.

    Returns:
        Distances in grid points, shape ``(fields n, fields n)``.
    """
    loc = np.tile(np.arange(n), fields)
    d = np.abs(loc[:, None] - loc[None, :])
    return np.minimum(d, n - d).astype(float)


def taper_matrix(c: float, n: int, fields: int = 3) -> np.ndarray:
    """Return the localization taper for stacked fields on a ring.

    On a ring of 40 points the taper is positive semi-definite for half-widths
    up to 10.

    Args:
        c: Half-width of the Gaspari-Cohn taper in grid points.
        n: Number of grid points on the ring.
        fields: Number of stacked fields.

    Returns:
        The taper, shape ``(fields n, fields n)``.
    """
    return gaspari_cohn(ring_distance(n, fields), c)


def pooled_covariance(A: np.ndarray, dof: float, n: int) -> np.ndarray:
    """Return a covariance that depends only on the separation of grid points.

    The sample covariance of the deviations ``A`` is averaged over all
    rotations of the ring.

    Args:
        A: Deviations of the stacked fields, shape ``(fields n, members)``.
        dof: Number the sum of products is divided by.
        n: Number of grid points on the ring.

    Returns:
        The pooled covariance, shape ``(fields n, fields n)``.
    """
    fields = A.shape[0] // n
    A3, c = A.reshape(fields, n, -1), np.zeros((fields, fields, n))
    for k in range(n):
        c[:, :, k] = np.einsum("plj,qlj->pq", A3, np.roll(A3, -k, axis=1)) / dof
    lag = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n
    return c[:, :, lag].transpose(0, 2, 1, 3).reshape(fields * n, fields * n)


def structured(
    D: np.ndarray, weight: float, variant: str, taper: np.ndarray | None, n: int
) -> np.ndarray:
    """Return the covariance of deviations, pooled and tapered as asked.

    Args:
        D: Deviations, shape ``(fields n, k)``.
        weight: Number the sum of products ``D D^T`` is divided by.
        variant: One of :data:`VARIANTS`; the pooled variants average over the
            rotations of the ring.
        taper: Localization taper, or ``None`` for none.
        n: Number of grid points on the ring.

    Returns:
        The covariance, shape ``(fields n, fields n)``.
    """
    C = pooled_covariance(D, n * weight, n) if variant.startswith("pooled") else D @ D.T / weight
    return C if taper is None else C * taper


def about_overall_mean(g: np.ndarray, n: int) -> np.ndarray:
    """Return the deviations of each field from its mean over grid points and members.

    Args:
        g: Stacked fields of every member, shape ``(fields n, members)``.
        n: Number of grid points on the ring.

    Returns:
        The deviations, with the shape of ``g``.
    """
    fields = g.shape[0] // n
    return g - np.repeat(g.reshape(fields, n, -1).mean((1, 2)), n)[:, None]


def ensemble_covariance(
    g: np.ndarray, variant: str, taper: np.ndarray | None, n: int
) -> np.ndarray:
    """Return the structured sample covariance of an ensemble.

    Args:
        g: Stacked fields of every member, shape ``(fields n, members)``.
        variant: One of :data:`VARIANTS`.
        taper: Localization taper, or ``None`` for none.
        n: Number of grid points on the ring.

    Returns:
        The covariance, shape ``(fields n, fields n)``.
    """
    ne = g.shape[1]
    if variant == "pooled-total":
        return structured(about_overall_mean(g, n), ne - 1 / n, variant, taper, n)
    return structured(g - g.mean(1, keepdims=True), ne - 1, variant, taper, n)
