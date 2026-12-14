"""Ensemble Kalman inversion with structured covariances.

* :mod:`lorenzderby.ensemble.covariance`: Gaspari-Cohn localization and
  pooling of sample covariances over the translation symmetry of the grid;
* :mod:`lorenzderby.ensemble.steps`: one iteration of TEKI, ETKI, IEKF and UKI
  written in physical variables, so that those covariance structures can be
  applied.

The paper's own implementations of the four methods are used, unmodified,
through :mod:`lorenzderby.reference`.
"""
