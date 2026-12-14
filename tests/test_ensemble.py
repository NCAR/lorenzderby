"""Tests of the covariance structures of the ensemble methods."""

from __future__ import annotations

import numpy as np

from lorenzderby.ensemble import covariance as cov


def test_gaspari_cohn_shape():
    """The taper is 1 at zero distance, decreasing, and 0 beyond twice its width."""
    d = np.linspace(0, 12, 49)
    w = cov.gaspari_cohn(d, 4.0)
    assert w[0] == 1.0
    assert np.all(np.diff(w) <= 1e-12)
    assert np.all(w[d >= 8.0] == 0.0)
    assert np.all((w >= 0) & (w <= 1))


def test_taper_matrix_is_symmetric_and_periodic():
    """The taper depends on the distance around the ring, for all three fields."""
    n = 40
    T = cov.taper_matrix(4, n)
    assert T.shape == (3 * n, 3 * n)
    np.testing.assert_array_equal(T, T.T)
    np.testing.assert_array_equal(np.diag(T), 1.0)
    assert T[0, n - 1] == T[0, 1]  # neighbours across the seam
    assert T[0, n + 1] == T[0, 1]  # same distance in another field
    assert np.linalg.eigvalsh(T).min() > -1e-10


def test_plain_covariance_is_the_sample_covariance():
    """Without structure the ensemble covariance is NumPy's."""
    rng = np.random.default_rng(0)
    g = rng.normal(size=(12, 7))
    np.testing.assert_allclose(cov.ensemble_covariance(g, "plain", None, 4), np.cov(g))


def test_pooled_covariance_depends_only_on_separation():
    """Pooling gives the same covariance for every pair with the same lag."""
    n, rng = 8, np.random.default_rng(1)
    g = rng.normal(size=(3 * n, 5))
    C = cov.ensemble_covariance(g, "pooled", None, n)
    np.testing.assert_allclose(C, C.T, atol=1e-12)
    shift = np.roll(np.arange(n), 1)
    idx = np.concatenate([shift, n + shift, 2 * n + shift])
    np.testing.assert_allclose(C[np.ix_(idx, idx)], C, atol=1e-12)
    # the pooled variance of a field is the mean of its sample variances
    np.testing.assert_allclose(C[0, 0], np.var(g[:n], axis=1, ddof=1).mean())


def test_pooled_total_works_with_one_member():
    """Deviations from the mean over grid points give a covariance from one run."""
    n, rng = 8, np.random.default_rng(2)
    g = rng.normal(size=(3 * n, 1))
    C = cov.ensemble_covariance(g, "pooled-total", None, n)
    assert np.all(np.isfinite(C))
    assert C[0, 0] > 0
    np.testing.assert_allclose(C[0, 0], np.var(g[:n, 0], ddof=1))
