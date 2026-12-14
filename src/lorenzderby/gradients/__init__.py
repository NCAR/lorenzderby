"""Ways of estimating the gradient of the misfit of a noisy, chaotic model.

* :mod:`lorenzderby.gradients.finite_difference`: central differences in one
  coordinate, in every coordinate, or along random directions;
* :mod:`lorenzderby.gradients.tangent`: the tangent-linear ("forward-mode")
  gradient for one unknown;
* :mod:`lorenzderby.gradients.adjoint`: the discrete adjoint ("backpropagation")
  gradient for 40 unknowns;
* :mod:`lorenzderby.gradients.shadowing`: least-squares shadowing, which stays
  bounded where the tangent and adjoint gradients grow exponentially.
"""
