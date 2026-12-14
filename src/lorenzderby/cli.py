"""Command-line interface: ``lorenzderby run configs/fig5.yaml``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from lorenzderby import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of the ``lorenzderby`` command.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="lorenzderby",
        description="Optimizer races on the Lorenz-96 inverse problems of Gjini et al. (2026).",
    )
    parser.add_argument("--version", action="version", version=f"lorenzderby {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="make the missing optimizer runs, then tables and figure")
    run.add_argument("config", help="YAML file of the experiment")
    run.add_argument("--procs", type=int, default=None, help="processes (default: all cores)")
    run.add_argument("--rerun", action="store_true", help="repeat runs that are already stored")
    run.add_argument("--no-plot", action="store_true", help="skip the figure")

    table = sub.add_parser("table", help="write the summary tables from the stored runs")
    table.add_argument("config", help="YAML file of the experiment")

    plot = sub.add_parser("plot", help="draw the figure from the stored runs")
    plot.add_argument("config", help="YAML file of the experiment")

    sub.add_parser("list", help="list the experiments")

    sub.add_parser("fetch", help="download and verify the paper's reference code")

    convert = sub.add_parser(
        "convert", help="convert pickle caches of the original scripts to results archives"
    )
    convert.add_argument("--results", default="results", help="directory holding the pickles")
    convert.add_argument("--configs", default="configs", help="directory holding the YAML files")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``lorenzderby`` command.

    Args:
        argv: Arguments; the command line by default.

    Returns:
        The exit status, 0 on success.
    """
    args = build_parser().parse_args(argv)
    if args.command == "list":
        from lorenzderby.experiments import EXPERIMENTS, get_experiment

        for name in EXPERIMENTS:
            summary = (get_experiment(name).__doc__ or "").strip().splitlines()[0]
            print(f"{name:14s} {summary}")
    elif args.command == "fetch":
        from lorenzderby import reference

        print(reference.fetch())
    elif args.command == "convert":
        from lorenzderby import legacy

        legacy.convert_all(args.results, args.configs)
    else:
        from lorenzderby.experiments import run_experiment

        if args.command == "run":
            run_experiment(
                args.config, n_proc=args.procs, rerun=args.rerun, figure=not args.no_plot
            )
        elif args.command == "table":
            run_experiment(args.config, run=False, figure=False)
        else:
            run_experiment(args.config, run=False, tables=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
