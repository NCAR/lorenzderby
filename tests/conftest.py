"""Shared fixtures and the handling of tests that need the reference code."""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
DATA = Path(__file__).resolve().parent / "data"


@pytest.fixture(scope="session")
def reference_code():
    """Provide the paper's reference code, skipping the test if it is unavailable.

    The code is downloaded from Zenodo on first use, so tests that use this
    fixture need network access once.
    """
    from lorenzderby import reference

    try:
        return reference.load()
    except Exception as error:  # no network, or the archive changed
        pytest.skip(f"reference code unavailable: {error}")


@pytest.fixture(scope="session")
def const_problem(reference_code):
    """Provide the one-unknown problem."""
    from lorenzderby.problems import get_problem

    return get_problem("const")


@pytest.fixture(scope="session")
def grid_problem(reference_code):
    """Provide the 40-unknown problem."""
    from lorenzderby.problems import get_problem

    return get_problem("grid")
