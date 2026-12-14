"""Tests of the YAML helpers and of the experiment configuration files."""

from __future__ import annotations

import pytest

from conftest import CONFIGS
from lorenzderby import config
from lorenzderby.experiments import EXPERIMENTS, get_experiment, load_settings

#: Optimizer runs each shipped configuration describes.
N_JOBS = {
    "fig5": 31700,
    "fig6": 2500,
    "lm_wide_step": 2800,
    "precond_sgd": 8900,
    "emulators": 3700,
    "lbfgs": 4500,
    "shadowing": 3000,
    "eki_speedups": 40600,
}


def test_expand_grid_orders_blocks_then_fields():
    """Blocks expand in order, with the first field varying slowest."""
    blocks = [{"a": [1, 2], "b": "x"}, {"a": 3, "b": ["y", "z"]}]
    assert config.expand_grid(blocks, ("a", "b")) == [(1, "x"), (2, "x"), (3, "y"), (3, "z")]


def test_expand_grid_reports_missing_field():
    """A block without one of the fields is an error."""
    with pytest.raises(KeyError):
        config.expand_grid([{"a": 1}], ("a", "b"))


def test_ints_accepts_list_and_range():
    """Integer lists can be written out or given as a range."""
    assert config.ints([3, 1]) == (3, 1)
    assert config.ints({"start": 2, "stop": 9, "step": 3}) == (2, 5, 8)


def test_number_keeps_none_and_reads_scientific_notation():
    """YAML reads ``1e-3`` as a string; it must still become a number."""
    assert config.number(None) is None
    assert config.number("1e-3") == 1e-3
    assert config.number(4) == 4
    assert isinstance(config.number(4), int)


def test_load_yaml_requires_experiment_entry(tmp_path):
    """A file without an ``experiment`` entry is rejected."""
    path = tmp_path / "bad.yaml"
    path.write_text("n_experiments: 3\n")
    with pytest.raises(ValueError, match="experiment"):
        config.load_yaml(path)


def test_every_experiment_has_a_config():
    """There is one YAML file per experiment, and nothing else."""
    assert sorted(p.stem for p in CONFIGS.glob("*.yaml")) == sorted(EXPERIMENTS)


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_config_loads_and_lists_jobs(name):
    """Each shipped configuration parses and describes the expected runs."""
    module, settings = load_settings(CONFIGS / f"{name}.yaml")
    assert module is get_experiment(name)
    assert name == module.NAME
    assert settings.n_experiments == 100
    assert settings.targets == (1.0, 1.1, 1.2)
    jobs = module.jobs(settings)
    assert len(jobs) == N_JOBS[name]
    assert len(set(jobs)) == len(jobs)


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_experiment_module_protocol(name):
    """Every experiment module provides what the driver calls."""
    module = get_experiment(name)
    for attribute in (
        "NAME",
        "KEY_FIELDS",
        "Settings",
        "jobs",
        "job_done",
        "run_job",
        "write_tables",
        "make_figure",
    ):
        assert hasattr(module, attribute), attribute
    assert module.__doc__


def test_unknown_experiment_is_rejected():
    """Asking for an experiment that does not exist names the choices."""
    with pytest.raises(ValueError, match="fig5"):
        get_experiment("nope")
