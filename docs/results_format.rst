Results files
=============

Each experiment keeps its optimizer runs in ``<results_dir>/<name>_runs.npz``,
with a readable description next to it in ``<name>_runs.json``. Summary tables
are CSV files and the figure is a PNG, all in the same directory.

.. automodule:: lorenzderby.store
   :no-members:
   :no-index:

Reading results
---------------

.. code-block:: python

   from lorenzderby.experiments import load_results

   settings, results = load_results("fig6", "results")
   record = results["grad"][("Adam", 0.2, 20, 0)]   # optimizer, learning rate, k, seed
   record["rmse"]                                   # RMSE after every iteration

Without this package, with NumPy alone:

.. code-block:: python

   import json
   import numpy as np

   with np.load("results/fig6_runs.npz") as archive:
       meta = json.loads(str(archive["__meta__"]))
       keys = meta["groups"]["grad"]["keys"]        # one key per row
       rmse = archive["grad/rmse"]                  # padded with nan
       length = archive["grad/rmse#len"]            # true lengths
