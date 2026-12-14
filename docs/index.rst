lorenzderby
===========

Optimizer races on the Lorenz-96 inverse problems of Gjini et al. (2026),
`The Ensemble Kalman Inversion Race <https://doi.org/10.1029/2025MS005629>`_
(*Journal of Advances in Modeling Earth Systems*).

The paper compares four ensemble Kalman inversion methods (TEKI, ETKI, UKI and
IEKF) on problems whose forward model is chaotic and noisy. This library
reruns the paper's two Lorenz-96 problems and adds other optimizers to the
race: SGD-style optimizers, Levenberg-Marquardt with a wide step,
preconditioned SGD, emulators, L-BFGS, least-squares shadowing gradients, and
ensemble methods with structured covariances. Each comparison is an
*experiment* described by a YAML file.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   getting_started
   experiments/index
   results_format
   api
