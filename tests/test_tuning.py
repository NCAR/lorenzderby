"""Tests of the tuning rule and the bookkeeping of targets."""

from __future__ import annotations

import numpy as np

from lorenzderby import tuning


def _summary(ok, runs):
    """Build the summary of a setting from success flags and run counts."""
    return dict(ok=np.array(ok, bool), runs=np.array(runs, float))


def test_reliable_setting_beats_cheaper_unreliable_one():
    """Reaching the target often enough comes before cost."""
    cheap = _summary([1, 0, 0, 0], [1, 1, 1, 1])
    reliable = _summary([1, 1, 1, 1], [50, 50, 50, 50])
    assert tuning.pick_best([cheap, reliable], 0.9) is reliable


def test_cheapest_of_the_reliable_settings_wins():
    """Among reliable settings the one with fewest mean runs is chosen."""
    a, b = _summary([1, 1], [10, 30]), _summary([1, 1], [15, 15])
    assert tuning.pick_best([a, b], 0.9) is b


def test_highest_success_rate_wins_if_none_is_reliable():
    """Without a reliable setting, the success rate decides."""
    a, b = _summary([1, 0, 0, 0], [1, 1, 1, 1]), _summary([1, 1, 0, 0], [9, 9, 9, 9])
    assert tuning.pick_best([a, b], 0.9) is b


def test_first_candidate_wins_ties_and_empty_gives_none():
    """Ties go to the first setting; no settings give ``None``."""
    a, b = _summary([1], [5]), _summary([1], [5])
    assert tuning.pick_best([a, b], 0.9) is a
    assert tuning.pick_best([], 0.9) is None


def test_target_log_records_first_crossings():
    """Each target is recorded once, when the RMSE first drops below it."""
    log = tuning.TargetLog((1.0, 1.1, 1.2), 2)
    log.update(1.5, 1, np.zeros(2))
    assert not log.hit.any()
    log.update(1.05, 2, np.ones(2))
    assert log.hit.tolist() == [False, True, True]
    assert not log.done
    log.update(0.9, 3, np.full(2, 2.0))
    assert log.done
    assert log.runs.tolist() == [3, 2, 2]
    np.testing.assert_array_equal(log.phi, [[2, 2], [1, 1], [1, 1]])


def test_hits_from_trace():
    """The first check below each target gives its cost and estimate."""
    runs, rmse = np.array([1, 5, 9]), np.array([3.0, 1.15, 0.5])
    hit_runs, hit_phi = tuning.hits_from_trace(
        (1.0, 1.2), runs, rmse, lambda i: np.array([float(i)]), 1
    )
    assert hit_runs.tolist() == [9, 5]
    assert hit_phi.ravel().tolist() == [2, 1]


def test_summarise_hits_counts_full_cost_of_misses():
    """An experiment that misses the target counts every run it made."""
    records = [
        dict(
            hit_runs=np.array([4.0]),
            hit_phi=np.array([[8.0]]),
            total_runs=9,
            phi_end=np.array([0.0]),
        ),
        dict(
            hit_runs=np.array([np.nan]),
            hit_phi=np.array([[np.nan]]),
            total_runs=20,
            phi_end=np.array([10.0]),
        ),
    ]
    out = tuning.summarise_hits(records, 0, np.array([8.0]))
    assert out["ok"].tolist() == [True, False]
    assert out["runs"].tolist() == [4, 20]
    assert out["err"].tolist() == [0, 2]
