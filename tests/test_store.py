"""Tests of the results archive."""

from __future__ import annotations

import json

import numpy as np

from lorenzderby import store


def _results():
    """Build results with every kind of key component and field."""
    return {
        "a": {
            ("SGD", 1e-3, None, 0): dict(
                runs=3.0,
                ok=True,
                end="target",
                n=7,
                rmse=np.array([2.0, 1.5, 0.9]),
                phi=np.array([[1.0, np.nan], [3.0, 4.0]]),
            ),
            ("Adam", 0.2, "exact", 1): dict(
                runs=np.nan,
                ok=False,
                end="iteration cap",
                n=0,
                rmse=np.array([]),
                phi=np.array([[5.0, 6.0], [7.0, 8.0]]),
            ),
        },
        "b": {(4,): dict(x=np.arange(3))},
    }


def test_round_trip(tmp_path):
    """Results read back equal what was written, keys and values alike."""
    results = _results()
    fields = {"a": ("optimizer", "lr", "gradient", "seed"), "b": ("seed",)}
    path = store.save_results(tmp_path / "demo", "demo", {"n": 2}, results, fields)
    assert path.suffix == ".npz"
    meta, loaded = store.load_results(path)
    assert meta["experiment"] == "demo"
    assert meta["settings"] == {"n": 2}
    assert meta["format"] == store.FORMAT_VERSION
    assert set(loaded) == {"a", "b"}
    for group, records in results.items():
        assert list(loaded[group]) == list(records)
        for key, record in records.items():
            for field, value in record.items():
                got = loaded[group][key][field]
                if isinstance(value, np.ndarray):
                    np.testing.assert_array_equal(got, value)
                elif isinstance(value, float) and np.isnan(value):
                    assert np.isnan(got)
                else:
                    assert got == value


def test_archive_needs_no_pickle(tmp_path):
    """The archive opens with pickle disabled."""
    path = store.save_results(
        tmp_path / "demo.npz",
        "demo",
        {},
        _results(),
        {"a": ("o", "lr", "g", "seed"), "b": ("seed",)},
    )
    with np.load(path, allow_pickle=False) as archive:
        assert "__meta__" in archive.files
        assert "a/rmse#len" in archive.files


def test_readable_sidecar(tmp_path):
    """A JSON file next to the archive describes it without listing the keys."""
    path = store.save_results(
        tmp_path / "demo.npz",
        "demo",
        {"n": 2},
        _results(),
        {"a": ("o", "lr", "g", "seed"), "b": ("seed",)},
    )
    side = json.loads(path.with_suffix(".json").read_text())
    assert side["experiment"] == "demo"
    assert side["groups"]["a"]["key_fields"] == ["o", "lr", "g", "seed"]
    assert "keys" not in side["groups"]["a"]


def test_results_path(tmp_path):
    """The archive of an experiment is named after it."""
    assert store.results_path(tmp_path, "fig5") == tmp_path / "fig5_runs.npz"
