"""Tests of the gradient estimators."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from lorenzderby.gradients import adjoint, finite_difference, shadowing, tangent


def _quadratic(v):
    """A smooth loss with gradient ``[2 v_0, 6 v_1, -1]``."""
    return v[0] ** 2 + 3 * v[1] ** 2 - v[2]


def test_coordinate_gradient_is_exact_for_a_quadratic():
    """Central differences of a quadratic are exact."""
    v = np.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(
        finite_difference.coordinate_gradient(_quadratic, v, 0.3), [2.0, -12.0, -1.0]
    )


def test_random_direction_gradient_is_unbiased():
    """Averaged over many directions the estimate approaches the gradient."""
    np.random.seed(0)
    v = np.array([1.0, -2.0, 0.5])
    g = finite_difference.random_direction_gradient(_quadratic, v, 0.1, 4000)
    np.testing.assert_allclose(g, [2.0, -12.0, -1.0], atol=0.5)


def test_random_direction_gradient_with_transform():
    """With a transform ``T`` the estimate approaches ``T`` times the gradient."""
    np.random.seed(1)
    v, T = np.array([1.0, -2.0, 0.5]), np.diag([2.0, 0.5, 1.0])
    g = finite_difference.random_direction_gradient(_quadratic, v, 0.1, 4000, transform=T)
    np.testing.assert_allclose(g, T @ [2.0, -12.0, -1.0], atol=0.6)


def test_lorenz_jacobian_products_are_adjoint():
    """``<A z, w>`` equals ``<z, A^T w>`` for the Lorenz-96 Jacobian."""
    rng = np.random.default_rng(0)
    x, z, w = rng.normal(size=(3, 5, 40))
    lhs = np.sum(shadowing.jacobian_product(x, z) * w)
    rhs = np.sum(z * shadowing.jacobian_transpose_product(x, w))
    assert lhs == pytest.approx(rhs, rel=1e-12)


@pytest.mark.reference
def test_tangent_gradient_matches_a_finite_difference(const_problem):
    """With the same initial condition the tangent gradient is the derivative of the misfit.

    The check uses a short simulation: over the full length chaos makes finite
    differences of a single trajectory meaningless.
    """
    P, v, h = replace(const_problem, t_sim=5), np.array([-0.4]), 1e-6
    np.random.seed(3)
    g = tangent.misfit_gradient(P, v)
    values = []
    for sign in (1, -1):
        np.random.seed(3)  # same initial-condition draw
        values.append(P.misfit(v + sign * h))
    assert g[0] == pytest.approx((values[0] - values[1]) / (2 * h), rel=1e-3)


@pytest.mark.reference
def test_adjoint_gradient_matches_a_directional_difference(grid_problem, reference_code):
    """The adjoint gradient predicts the change of the misfit along a direction.

    As for the tangent gradient, the check uses a short simulation.
    """
    P, rng = replace(grid_problem, t_sim=5), np.random.default_rng(4)
    v, d, h = 0.3 * rng.normal(size=P.n), rng.normal(size=P.n), 1e-6
    x_init = P.x0 + 0.1 * rng.normal(size=P.n_x)
    g = adjoint.misfit_gradient(P, v, x_init=x_init)

    def misfit(u):
        """Evaluate the misfit from the fixed initial condition."""
        W = reference_code.grid_model.runge_kutta_v(P.forcing(u), x_init, P.dt, P.t_sim)
        W = W[int(P.spinup / P.dt) :]
        r = P.r_sqrt_inv @ (np.r_[W.mean(0), W.std(0, ddof=1)] - P.y)
        return 0.5 * r @ r

    fd = (misfit(v + h * d) - misfit(v - h * d)) / (2 * h)
    assert g @ d == pytest.approx(fd, rel=1e-3)


@pytest.mark.reference
def test_shadowing_adjoint_agrees_with_tangent(grid_problem):
    """The LSS gradient equals the LSS Jacobian applied to the same weights."""
    P = grid_problem
    np.random.seed(0)
    W, _ = shadowing.run_model(P, np.random.normal(0, 1, P.n))
    lss = shadowing.LSS(W[:400], P.dt)
    a = np.random.normal(size=P.n_y)
    b_par = P.forcing_jacobian
    np.testing.assert_allclose(lss.gradient(a, b_par), lss.jacobian(b_par).T @ a, atol=1e-8)
