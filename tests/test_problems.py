"""Tests of the test problems and of the reference-code loader."""

from __future__ import annotations

import numpy as np
import pytest

from lorenzderby import reference
from lorenzderby.problems import CountedResidual, get_problem


def test_digests_cover_the_needed_files():
    """Every file of the archive that is used has a recorded SHA-256 digest."""
    assert len(reference.SHA256) == 15
    assert all(len(digest) == 64 for digest in reference.SHA256.values())
    assert "main/EnsembleKalmanAlgorithms.py" in reference.SHA256


def test_reference_dir_honours_the_environment(monkeypatch, tmp_path):
    """The environment variable chooses where the reference code is kept."""
    monkeypatch.setenv(reference.ENV_VAR, str(tmp_path / "elsewhere"))
    assert reference.reference_dir() == tmp_path / "elsewhere"


def test_verify_rejects_a_missing_or_altered_file(tmp_path):
    """Files that are absent or do not match their digest are refused."""
    with pytest.raises(reference.ReferenceCodeError, match="missing"):
        reference.verify(tmp_path)
    for name in reference.SHA256:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("not the reference code\n")
    with pytest.raises(reference.ReferenceCodeError):
        reference.verify(tmp_path)


def test_unknown_problem_is_rejected(reference_code):
    """Only the two problems of the paper exist."""
    with pytest.raises(ValueError, match="unknown problem"):
        get_problem("lorenz63")


@pytest.mark.reference
@pytest.mark.parametrize("name, n", [("const", 1), ("grid", 40)])
def test_problem_shapes(reference_code, name, n):
    """The problems have the sizes given in the paper."""
    P = get_problem(name)
    assert (P.n, P.n_x, P.n_y) == (n, 40, 80)
    assert P.truth.shape == (n,)
    assert P.y.shape == (80,)
    assert P.R.shape == (80, 80)
    assert P.forcing_jacobian.shape == (40, n)


@pytest.mark.reference
@pytest.mark.parametrize("name", ["const", "grid"])
def test_whitening_round_trip(reference_code, name):
    """``to_v`` inverts ``to_phi``, and the prior mean is the origin."""
    P = get_problem(name)
    v = np.linspace(-1, 1, P.n)
    np.testing.assert_allclose(P.to_v(P.to_phi(v)), v, atol=1e-12)
    np.testing.assert_allclose(P.to_phi(np.zeros(P.n)), P.mu)
    assert P.forcing(v).shape == (40,)


@pytest.mark.reference
def test_forward_model_is_seeded_and_noisy(const_problem):
    """The same seed repeats a run; different seeds give different noise."""
    P, v = const_problem, np.zeros(1)
    np.random.seed(1)
    a = P.run(v)
    np.random.seed(1)
    b = P.run(v)
    np.random.seed(2)
    c = P.run(v)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a.shape == (80,)


@pytest.mark.reference
def test_rmse_is_small_at_the_truth(grid_problem):
    """At the true forcing the RMSE (Eq. 36) is about one; far away it is large."""
    P = grid_problem
    np.random.seed(0)
    assert P.rmse(P.to_v(P.truth)) < 1.6
    assert P.rmse(P.to_v(P.truth + 6.0)) > 3.0
    assert P.rms_error(P.truth + 2.0) == pytest.approx(2.0)


@pytest.mark.reference
def test_counted_residual_counts_and_logs(const_problem):
    """Every evaluation is counted; ``residual`` also logs the RMSE."""
    P = const_problem
    np.random.seed(0)
    c = CountedResidual(P)
    v = np.array([0.2])
    r = c.residual(v)
    assert r.shape == (P.n_y + P.n,)
    assert c.runs == 1
    assert len(c.trace) == 1
    c.loss(v)
    assert c.runs == 2
    assert len(c.trace) == 1
    assert c.jac(v, "forward", 1.0).shape == (P.n_y + P.n, P.n)
    assert c.runs == 3  # the residual at v is reused
    assert c.jac(v, "central", 1.0).shape == (P.n_y + P.n, P.n)
    assert c.runs == 5
