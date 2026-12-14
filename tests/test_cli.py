"""Tests of the command-line interface."""

from __future__ import annotations

import pytest

from lorenzderby import __version__
from lorenzderby.cli import build_parser, main
from lorenzderby.experiments import EXPERIMENTS


def test_list_names_every_experiment(capsys):
    """``lorenzderby list`` prints one line per experiment."""
    assert main(["list"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [line.split()[0] for line in lines] == list(EXPERIMENTS)


def test_version(capsys):
    """``lorenzderby --version`` prints the version."""
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_run_arguments():
    """The ``run`` command reads its options."""
    args = build_parser().parse_args(["run", "configs/fig5.yaml", "--procs", "2", "--no-plot"])
    assert (args.command, args.config, args.procs, args.no_plot, args.rerun) == (
        "run",
        "configs/fig5.yaml",
        2,
        True,
        False,
    )


def test_a_command_is_required():
    """Without a command the parser exits with an error."""
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code != 0
