Getting started
===============

Install
-------

.. code-block:: bash

   pip install -e ".[dev,docs]"

Python 3.10 or later. The dependencies are NumPy, SciPy, Numba, Matplotlib and
PyYAML.

The reference code
------------------

The forward models, the data of the test problems and the four ensemble
methods are the authors' own code, `Zenodo record 20187444
<https://zenodo.org/records/20187444>`_ (CC BY 4.0). It is not part of this
repository. :mod:`lorenzderby.reference` downloads the files it needs the
first time they are used, checks each one against a recorded SHA-256 digest,
and imports them unmodified. To fetch them ahead of time:

.. code-block:: bash

   lorenzderby fetch

They are kept in ``~/.cache/lorenzderby``; set ``LORENZDERBY_REFERENCE_DIR``
to choose another place, or put a copy of the archive in ``./the-eki-race``.

Run an experiment
-----------------

.. code-block:: bash

   lorenzderby run configs/fig5.yaml

This makes the optimizer runs that are not stored yet, writes the summary
tables (CSV) and draws the figure, all in the ``results_dir`` named in the YAML
file. Runs are saved as they finish, so an interrupted experiment continues
where it stopped.

.. code-block:: bash

   lorenzderby run configs/fig5.yaml --procs 4   # limit the processes
   lorenzderby table configs/fig5.yaml           # tables only, from stored runs
   lorenzderby plot configs/fig5.yaml            # figure only, from stored runs
   lorenzderby list                              # the experiments

The later experiments compare against the earlier ones, so run them in the
order of :doc:`experiments/index`.

The same from Python:

.. code-block:: python

   from lorenzderby.experiments import run_experiment, load_results

   run_experiment("configs/fig5.yaml", n_proc=4)
   settings, results = load_results("fig5", "results")

Use the pieces
--------------

The problems, gradient estimators and optimizers can be used on their own:

.. code-block:: python

   import numpy as np
   from lorenzderby.problems import get_problem
   from lorenzderby.optimizers import Optimizer
   from lorenzderby.gradients.finite_difference import random_direction_gradient

   problem = get_problem("grid")            # 40 unknown forcings
   np.random.seed(0)
   v = np.random.normal(size=problem.n)     # a prior draw, in whitened units
   adam = Optimizer("Adam", lr=0.2, weight_decay=0.01)
   for _ in range(50):
       v = adam.step(v, random_direction_gradient(problem.misfit, v, h=0.3, k=20))
   print(problem.rmse(v), problem.rms_error(problem.to_phi(v)))

Unknowns are handled in *whitened* coordinates ``v``, in which the prior is a
standard normal: the forcing is ``phi = mu + B^1/2 v``.

Random numbers
--------------

The reference code draws the initial-condition noise of every model run from
NumPy's global random state. Every optimizer run of this package therefore
starts with ``numpy.random.seed(seed)`` and draws from the global state too,
which makes each run reproducible on its own, in any order and on any number
of processes.

How methods are compared
------------------------

A run stops when the RMSE of the model output at the current estimate (Eq. 36
of the paper) drops below a target, and its cost is the number of forward
model runs it made. Every method has settings to tune;
:mod:`lorenzderby.tuning` describes the rule that picks them.
