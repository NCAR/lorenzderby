"""Tests of the emulators."""

from __future__ import annotations

import numpy as np
import pytest

from lorenzderby.emulators import (
    EMULATORS,
    GPEmulator,
    emulated_loss,
    make_emulator,
    minimise_emulated,
)


def _linear_data(n=3, n_out=4, n_train=12, seed=0):
    """Draw training data from a linear map."""
    rng = np.random.default_rng(seed)
    A, b = rng.normal(size=(n_out, n)), rng.normal(size=n_out)
    X = rng.normal(size=(n_train, n))
    return A, b, X, X @ A.T + b


@pytest.mark.parametrize("rbf", [True, False])
def test_gp_recovers_a_linear_map(rbf):
    """Both Gaussian-process emulators reproduce a linear function."""
    A, b, X, S = _linear_data()
    emu = GPEmulator(rbf=rbf)
    emu.fit(X, S)
    v = np.array([0.3, -0.2, 0.1])
    np.testing.assert_allclose(emu.s(v), A @ v + b, atol=5e-2)
    np.testing.assert_allclose(emu.jac(v), A, atol=5e-2)


def test_gp_jacobian_matches_finite_differences():
    """The emulator's Jacobian is the derivative of its prediction."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(15, 2))
    S = np.c_[np.sin(X[:, 0]) + X[:, 1], X[:, 0] * X[:, 1]]
    emu = GPEmulator()
    emu.fit(X, S)
    v, h = np.array([0.2, -0.4]), 1e-5
    fd = np.array([(emu.s(v + h * e) - emu.s(v - h * e)) / (2 * h) for e in np.eye(2)]).T
    np.testing.assert_allclose(emu.jac(v), fd, atol=1e-5)


@pytest.mark.parametrize("inner", ["gn", "adam"])
def test_minimise_emulated_finds_the_minimiser(inner):
    """Both inner optimizers minimise ``0.5 |s(v)|^2 + 0.5 |v|^2``."""
    A, b, X, S = _linear_data(n=2, n_out=3, n_train=10, seed=2)
    emu = GPEmulator(rbf=False)
    emu.fit(X, S)
    v = minimise_emulated(emu, [np.zeros(2)], inner, 2)
    exact = np.linalg.solve(A.T @ A + np.eye(2), -A.T @ b)
    np.testing.assert_allclose(v, exact, atol=5e-2)
    assert emulated_loss(emu, v) <= emulated_loss(emu, np.zeros(2)) + 1e-12


@pytest.mark.reference
def test_symmetric_emulator_predicts_the_statistics(grid_problem):
    """A few runs suffice for the symmetry-aware emulator to predict a new one."""
    P = grid_problem
    assert "symmetric" in EMULATORS
    np.random.seed(0)
    X = np.random.normal(0, 1, size=(6, P.n))
    S = np.array([P.r_sqrt_inv @ (P.run(x) - P.y) for x in X])
    emu = make_emulator("symmetric", P)
    emu.fit(X, S)
    v = np.random.normal(0, 1, size=P.n)
    truth = P.r_sqrt_inv @ (P.run(v) - P.y)
    assert emu.jac(v).shape == (P.n_y, P.n)
    assert np.linalg.norm(emu.s(v) - truth) < 0.5 * np.linalg.norm(truth)
    h = 1e-5
    e = np.eye(P.n)[3]
    np.testing.assert_allclose(
        emu.jac(v)[:, 3], (emu.s(v + h * e) - emu.s(v - h * e)) / (2 * h), atol=1e-4
    )
