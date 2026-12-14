# lorenzderby

Optimizer races on the Lorenz-96 inverse problems of Gjini et al. (2026),
["The Ensemble Kalman Inversion Race"](https://doi.org/10.1029/2025MS005629)
(*Journal of Advances in Modeling Earth Systems*).

The paper compares four ensemble Kalman inversion methods (TEKI, ETKI, UKI,
IEKF) on problems whose forward model is chaotic and noisy. This library reruns
the paper's two Lorenz-96 problems and adds other optimizers to the race, each
as a reproducible experiment described by a YAML file:

| Experiment | What it tests | Config |
|---|---|---|
| `fig5` | Figure 5 of the paper (one unknown forcing) with SGD, SGD with momentum, Adam and AdamW added | `configs/fig5.yaml` |
| `fig6` | Figure 6 of the paper (40 unknown forcings) with the same optimizers | `configs/fig6.yaml` |
| `lm_wide_step` | Levenberg-Marquardt with a wide finite-difference Jacobian step | `configs/lm_wide_step.yaml` |
| `precond_sgd` | SGD preconditioned with a frozen Gauss-Newton Hessian | `configs/precond_sgd.yaml` |
| `emulators` | Fit an emulator of the statistics, then optimise the emulator | `configs/emulators.yaml` |
| `lbfgs` | L-BFGS with and without a line search | `configs/lbfgs.yaml` |
| `shadowing` | Optimizers driven by least-squares shadowing gradients | `configs/shadowing.yaml` |
| `eki_speedups` | The ensemble methods with localized and symmetry-pooled covariances | `configs/eki_speedups.yaml` |

## Install

```bash
pip install -e ".[dev,docs]"
```

Python 3.10 or later. The dependencies are NumPy, SciPy, Numba, Matplotlib and
PyYAML.

The forward models, the test-problem data and the four ensemble methods are the
authors' own code ([Zenodo record 20187444](https://zenodo.org/records/20187444),
CC BY 4.0). It is not part of this repository: it is downloaded the first time
it is needed, checked against recorded SHA-256 digests, and used unmodified.
Set `LORENZDERBY_REFERENCE_DIR` to choose where it is kept.

## Run an experiment

```bash
lorenzderby run configs/fig5.yaml
```

This makes the optimizer runs that are not stored yet, writes the summary
tables (CSV) and draws the figure, all in the `results_dir` named in the YAML
file. Runs are stored in a compressed NumPy archive as they finish, so an
interrupted experiment continues where it stopped. Useful variations:

```bash
lorenzderby run configs/fig5.yaml --procs 4      # limit the processes
lorenzderby table configs/fig5.yaml              # tables only, from stored runs
lorenzderby plot configs/fig5.yaml               # figure only, from stored runs
lorenzderby list                                 # the experiments
```

The later experiments compare against the earlier ones, so run them in the
order of the table above.

## Use the pieces

```python
import numpy as np
from lorenzderby.problems import get_problem
from lorenzderby.optimizers import Optimizer
from lorenzderby.gradients.finite_difference import random_direction_gradient

problem = get_problem("grid")  # 40 unknown forcings
np.random.seed(0)
v = np.random.normal(size=problem.n)  # a prior draw, in whitened units
adam = Optimizer("Adam", lr=0.2, weight_decay=0.01)
for _ in range(50):
    v = adam.step(v, random_direction_gradient(problem.misfit, v, h=0.3, k=20))
print(problem.rmse(v), problem.rms_error(problem.to_phi(v)))
```

## Documentation

```bash
sphinx-build -b html docs docs/_build/html
```

## Development

```bash
pre-commit install            # run ruff on every commit
ruff check . && ruff format --check .
pytest                        # unit and end-to-end tests
pytest -m regression          # rerun stored optimizer runs, compare bit for bit
```

Tests that need the reference code are skipped if it cannot be downloaded. The
regression tests compare against runs made on one machine (see
`tests/test_regression.py`); because the forward model is chaotic they only
pass with the same platform and library versions, so they are not part of the
default run.

## Versions

The version is not written in the source: it is derived from git tags when the
package is built or installed. To release version 1.2.3, tag the commit:

```bash
git tag -a v1.2.3 -m "lorenzderby 1.2.3"
```

Commits after a tag get a development version such as `1.2.4.dev3+g1a2b3c4`.
An editable install records the version when it is installed; rerun `pip
install -e .` after tagging to refresh it.

## Results in this repository

`results/` holds the summary tables (CSV) and figures (PNG) of the eight
experiments as run with the shipped configurations. The archives of the
individual optimizer runs (`results/*_runs.npz`) are not tracked; `lorenzderby
run` recreates them.

## License

Apache License 2.0; see `LICENSE` and `NOTICE`. Copyright 2026 University
Corporation for Atmospheric Research.
