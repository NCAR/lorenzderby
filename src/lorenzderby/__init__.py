"""Optimizer races on the Lorenz-96 inverse problems of Gjini et al. (2026).

The package compares ensemble Kalman inversion with gradient-based,
quasi-Newton, emulator-based and shadowing-based optimizers on the two
Lorenz-96 test problems of "The Ensemble Kalman Inversion Race"
(doi:10.1029/2025MS005629).

The most useful entry points are:

* :func:`lorenzderby.problems.get_problem` for the two test problems;
* :mod:`lorenzderby.optimizers`, :mod:`lorenzderby.gradients`,
  :mod:`lorenzderby.ensemble` and :mod:`lorenzderby.emulators` for the
  methods;
* :func:`lorenzderby.experiments.run_experiment` and the ``lorenzderby``
  command for the experiments, each of which is described by a YAML file.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    #: Version of the installed package, derived from the git tag it was built from.
    __version__ = version("lorenzderby")
except PackageNotFoundError:  # a source tree that was not installed
    __version__ = "0.0.0"

__all__ = ["__version__"]
