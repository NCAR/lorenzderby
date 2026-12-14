"""L-BFGS with a fixed step length and no line search.

This is what ``torch.optim.LBFGS`` does by default: a two-loop recursion over
the most recent curvature pairs, a pair kept only if ``y . s > 1e-10``, the
initial Hessian scale ``y . s / y . y``, and a first step scaled by
``min(1, 1 / |g|_1)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


class Done(Exception):  # noqa: N818 - a signal, not an error
    """Raised to end an optimisation early: target met, budget spent or diverged."""


def two_loop(g: np.ndarray, S: Sequence[np.ndarray], Y: Sequence[np.ndarray], gamma: float
             ) -> np.ndarray:
    """Return the L-BFGS search direction by the two-loop recursion.

    Args:
        g: Current gradient, shape ``(n,)``.
        S: Stored steps ``v_(k+1) - v_k``, oldest first.
        Y: Stored gradient differences ``g_(k+1) - g_k``, oldest first.
        gamma: Scale of the initial inverse Hessian.

    Returns:
        The direction ``-H g`` for the L-BFGS inverse Hessian ``H``, shape
        ``(n,)``.
    """
    q, alphas = g.copy(), []
    for s, y in zip(reversed(S), reversed(Y), strict=True):
        a = (s @ q) / (y @ s)
        alphas.append(a)
        q -= a * y
    q *= gamma
    for (s, y), a in zip(zip(S, Y, strict=True), reversed(alphas), strict=True):
        q += (a - (y @ q) / (y @ s)) * s
    return -q


def lbfgs_fixed(loss_grad: Callable[[np.ndarray], tuple[float, np.ndarray]], v: np.ndarray,
                lr: float, max_iter: int, history: int = 10, v_bound: float = 50.0
                ) -> np.ndarray:
    """Minimise a function with fixed-step L-BFGS.

    Args:
        loss_grad: Function returning the loss and its gradient at a point. It
            may raise :class:`Done` to stop the optimisation.
        v: Starting point, shape ``(n,)``.
        lr: Step length.
        max_iter: Number of iterations.
        history: Number of curvature pairs kept.
        v_bound: The run counts as diverged once a coordinate exceeds this in
            absolute value.

    Returns:
        The final point, shape ``(n,)``.

    Raises:
        Done: With the message ``"diverged"`` if the iterate leaves the bound
            or stops being finite, or whatever ``loss_grad`` raises.
    """
    S, Y, gamma, v_prev, g_prev = [], [], 1.0, None, None
    for it in range(max_iter):
        _, g = loss_grad(v)
        if it:
            s, y = v - v_prev, g - g_prev
            if y @ s > 1e-10:
                S, Y = ([*S, s])[-history:], ([*Y, y])[-history:]
                gamma = (y @ s) / (y @ y)
        d = two_loop(g, S, Y, gamma) if it else -g
        t = lr * min(1.0, 1.0 / np.abs(g).sum()) if it == 0 else lr
        v_prev, g_prev, v = v, g, v + t * d
        if not np.all(np.isfinite(v)) or np.abs(v).max() > v_bound:
            raise Done("diverged")
    return v
