Experiments
===========

Each experiment adds methods to the race of the paper. They are listed in the
order they were made, which is also the order to run them in: the figures of
the later ones compare against the stored results of the earlier ones.

.. automodule:: lorenzderby.experiments
   :no-members:
   :no-index:

.. toctree::
   :maxdepth: 1

   fig5
   fig6
   lm_wide_step
   precond_sgd
   emulators
   lbfgs
   shadowing
   eki_speedups

Running experiments from Python
-------------------------------

.. autofunction:: lorenzderby.experiments.run_experiment
   :no-index:

.. autofunction:: lorenzderby.experiments.load_results
   :no-index:
