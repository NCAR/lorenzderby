"""SGD, SGD with momentum, Adam and AdamW in whitened coordinates.

The update rules are those of ``torch.optim``. The optimizers minimise the
regularised loss ``misfit(v) + 0.5 |v|^2``: they are handed the gradient of the
misfit only and add the gradient ``v`` of the prior term themselves (as a
coupled L2 penalty, or for AdamW as decoupled weight decay toward the prior
mean).
"""

from __future__ import annotations

import numpy as np

#: Names accepted by :class:`Optimizer`.
FIRST_ORDER_METHODS = ("SGD", "SGD+mom", "Adam", "AdamW")


class Optimizer:
    """One of SGD, SGD with momentum, Adam and AdamW.

    Attributes:
        name: ``"SGD"``, ``"SGD+mom"``, ``"Adam"`` or ``"AdamW"``.
        lr: Learning rate, in whitened units.
        wd: Weight decay of AdamW. The prior precision in whitened units is 1.
        momentum: Momentum of ``"SGD+mom"``.
        betas: Decay rates of Adam's moment estimates.
        eps: Adam's term for numerical stability.
        t: Steps taken so far.
    """

    def __init__(self, name: str, lr: float, weight_decay: float = 1.0, momentum: float = 0.9,
                 betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8):
        """Set up an optimizer.

        Args:
            name: ``"SGD"``, ``"SGD+mom"``, ``"Adam"`` or ``"AdamW"``.
            lr: Learning rate, in whitened units.
            weight_decay: Weight decay of AdamW; ignored by the others.
            momentum: Momentum of ``"SGD+mom"``.
            betas: Decay rates of Adam's first and second moment estimates.
            eps: Adam's term for numerical stability.

        Raises:
            ValueError: If ``name`` is not a known optimizer.
        """
        if name not in FIRST_ORDER_METHODS:
            raise ValueError(f"unknown optimizer {name!r}; choose from {FIRST_ORDER_METHODS}")
        self.name, self.lr, self.wd, self.t = name, lr, weight_decay, 0
        self.momentum, self.betas, self.eps = momentum, tuple(betas), eps
        self.buf = self.m = self.s = 0.0

    def step(self, v: np.ndarray, g_misfit: np.ndarray) -> np.ndarray:
        """Take one step.

        Args:
            v: Current whitened unknowns, shape ``(n,)``.
            g_misfit: Gradient estimate of the data misfit at ``v``, without
                the prior term, shape ``(n,)``.

        Returns:
            The new whitened unknowns, shape ``(n,)``.
        """
        self.t += 1
        if self.name == "AdamW":
            g = g_misfit                           # prior handled as weight decay
            v = v - self.lr * self.wd * v
        else:
            g = g_misfit + v                       # gradient of the prior term 0.5*v^2
        if self.name == "SGD":
            return v - self.lr * g
        if self.name == "SGD+mom":
            self.buf = self.momentum * self.buf + g
            return v - self.lr * self.buf
        b1, b2 = self.betas
        self.m = b1 * self.m + (1 - b1) * g
        self.s = b2 * self.s + (1 - b2) * g * g
        m_hat = self.m / (1 - b1 ** self.t)
        s_hat = self.s / (1 - b2 ** self.t)
        return v - self.lr * m_hat / (np.sqrt(s_hat) + self.eps)
