"""Tests of the optimizers."""

from __future__ import annotations

import numpy as np
import pytest

from lorenzderby.optimizers import FIRST_ORDER_METHODS, Done, Optimizer, lbfgs_fixed, two_loop


def test_sgd_adds_the_prior_gradient():
    """SGD descends the misfit plus the prior term ``0.5 |v|^2``."""
    v, g = np.array([2.0, -1.0]), np.array([0.5, 0.5])
    np.testing.assert_allclose(Optimizer("SGD", 0.1).step(v, g), v - 0.1 * (g + v))


def test_momentum_accumulates():
    """The second step of SGD with momentum reuses the first gradient."""
    opt, v, g = Optimizer("SGD+mom", 0.1, momentum=0.5), np.zeros(1), np.ones(1)
    v1 = opt.step(v, g)
    v2 = opt.step(v1, g)
    np.testing.assert_allclose(v1, [-0.1])
    np.testing.assert_allclose(v2, v1 - 0.1 * (0.5 * 1.0 + (1.0 + v1)))


def test_adam_first_step_has_length_lr():
    """Adam's first step is the learning rate times the gradient's sign."""
    v = np.zeros(3)
    out = Optimizer("Adam", 0.3).step(v, np.array([5.0, -0.01, 2.0]))
    np.testing.assert_allclose(out, [-0.3, 0.3, -0.3], rtol=1e-5)


def test_adamw_decays_toward_the_prior_mean():
    """AdamW shrinks the unknowns by ``lr * weight_decay`` before its step."""
    v = np.array([10.0])
    out = Optimizer("AdamW", 0.1, weight_decay=0.5).step(v, np.array([1.0]))
    np.testing.assert_allclose(out, 10.0 - 0.1 * 0.5 * 10.0 - 0.1, rtol=1e-6)


def test_unknown_optimizer_is_rejected():
    """Only the four known names are accepted."""
    with pytest.raises(ValueError, match="unknown optimizer"):
        Optimizer("RMSprop", 0.1)
    assert len(FIRST_ORDER_METHODS) == 4


def test_two_loop_applies_the_inverse_hessian():
    """With exact curvature pairs the two-loop recursion returns ``-H^-1 g``."""
    H = np.diag([1.0, 4.0, 9.0])
    S = [np.eye(3)[i] for i in range(3)]
    Y = [H @ s for s in S]
    g = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(two_loop(g, S, Y, 1.0), -np.linalg.solve(H, g))


def test_lbfgs_fixed_minimises_a_quadratic():
    """Fixed-step L-BFGS with unit steps solves a small quadratic."""
    H = np.diag([1.0, 3.0, 10.0])
    b = np.array([1.0, -2.0, 0.5])

    def loss_grad(v):
        """Return the loss and gradient of a convex quadratic."""
        return 0.5 * v @ H @ v - b @ v, H @ v - b

    v = lbfgs_fixed(loss_grad, np.zeros(3), 1.0, 40)
    np.testing.assert_allclose(v, np.linalg.solve(H, b), atol=1e-8)


def test_lbfgs_fixed_stops_when_it_diverges():
    """Leaving the bound raises the stop signal."""
    with pytest.raises(Done, match="diverged"):
        lbfgs_fixed(lambda v: (-(v @ v), -2 * v), np.ones(2), 10.0, 50, v_bound=5.0)
