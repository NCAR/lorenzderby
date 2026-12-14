"""Stored optimizer runs are reproduced exactly.

Every run is seeded, so a rerun gives the same numbers down to the last bit,
as long as NumPy, SciPy and Numba do the same arithmetic. That holds on one
machine but not across platforms or library versions, and the forward model is
chaotic, so a difference in the last bit grows into a different run. These
tests are therefore not part of the default run; select them with::

    pytest -m regression

The fixtures were written by ``tests/make_regression_data.py`` on macOS
(arm64) with Python 3.12, NumPy 2.4, SciPy 1.17 and Numba 0.65.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import DATA
from lorenzderby import store
from lorenzderby.experiments import EXPERIMENTS, get_experiment

JOBS = json.loads((DATA / "regression_jobs.json").read_text())


def _as_job(job: list) -> tuple:
    """Turn a job read from JSON back into a tuple."""
    return tuple(job)


@pytest.mark.regression
@pytest.mark.reference
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_stored_runs_are_reproduced(reference_code, name):
    """Rerunning a stored run gives the same record, bit for bit."""
    module = get_experiment(name)
    meta, expected = store.load_results(DATA / f"regression_{name}.npz")
    settings = module.Settings.from_dict(meta["settings"])
    n_checked = 0
    for job in map(_as_job, JOBS[name]):
        for group, key, record in module.run_job(settings, job):
            stored = expected[group][key]
            assert set(record) == set(stored)
            for field, value in record.items():
                np.testing.assert_array_equal(
                    np.asarray(value), np.asarray(stored[field]), err_msg=f"{name} {job} {field}"
                )
            n_checked += 1
    assert n_checked == sum(len(records) for records in expected.values())
