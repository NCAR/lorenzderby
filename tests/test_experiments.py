"""End-to-end runs of small experiments."""

from __future__ import annotations

import csv

import pytest
import yaml

from conftest import CONFIGS
from lorenzderby import store
from lorenzderby.experiments import load_results, run_experiment


def _small_fig5(tmp_path) -> dict:
    """Shrink the Figure 5 configuration to a few seconds of computing."""
    raw = yaml.safe_load((CONFIGS / "fig5.yaml").read_text())
    raw.update(n_experiments=3, results_dir=str(tmp_path))
    raw["ensemble"]["sizes"] = [4, 8]
    raw["optimizers"]["learning_rates"] = {
        "SGD": [1e-3],
        "SGD+mom": [1e-4],
        "Adam": [0.4],
        "AdamW": [0.4],
    }
    raw["gradient"]["sweep"] = [0.5, 1.0]
    return raw


@pytest.mark.reference
@pytest.mark.slow
def test_fig5_runs_end_to_end(reference_code, tmp_path):
    """A small Figure 5 experiment produces its archive, table and figure, and resumes."""
    raw = _small_fig5(tmp_path)
    results = run_experiment(raw, n_proc=2)
    assert len(results["lm"]) == 3
    assert len(results["eki"]) == 3 * 3 * (3 * 2 + 1)  # targets, seeds, sizes (+ UKI)
    assert len(results["grad"]) == 3 * (4 * 3 + 2)  # seeds, (optimizers x gradients + noise)
    assert (tmp_path / "fig5.png").stat().st_size > 10_000
    with open(tmp_path / "fig5_summary.csv") as fh:
        rows = list(csv.reader(fh))
    assert rows[0][0] == "method"
    assert {row[0] for row in rows[1:]} == {
        "TEKI",
        "ETKI",
        "UKI",
        "IEKF",
        "SGD",
        "SGD+mom",
        "Adam",
        "AdamW",
        "LM",
    }

    settings, stored = load_results("fig5", tmp_path)
    assert settings.n_experiments == 3
    assert {g: len(r) for g, r in stored.items()} == {g: len(r) for g, r in results.items()}

    # a second call finds every run stored and repeats none
    before = store.results_path(tmp_path, "fig5").stat().st_mtime_ns
    run_experiment(raw, n_proc=1, tables=False, figure=False)
    assert store.results_path(tmp_path, "fig5").stat().st_mtime_ns == before


@pytest.mark.reference
@pytest.mark.slow
def test_lm_wide_step_runs_without_figure(reference_code, tmp_path):
    """An experiment on both problems runs and writes its table."""
    raw = yaml.safe_load((CONFIGS / "lm_wide_step.yaml").read_text())
    raw.update(
        n_experiments=2,
        results_dir=str(tmp_path),
        problems=["const"],
        max_iterations={"const": 100},
        jacobians=[{"mode": "relative", "step": [None]}, {"mode": "forward", "step": [1.0, 8.0]}],
    )
    results = run_experiment(raw, n_proc=1, figure=False)
    assert len(results["const"]) == 6
    assert (tmp_path / "lm_wide_step.csv").exists()


def test_missing_results_give_a_helpful_error(tmp_path):
    """Asking for results that were never computed says what to run."""
    with pytest.raises(FileNotFoundError, match="lorenzderby run"):
        load_results("fig6", tmp_path)
