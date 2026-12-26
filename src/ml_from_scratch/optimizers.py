"""First-order optimisers that update a list of parameter arrays in place."""

from __future__ import annotations

import numpy as np

Arrays = list[np.ndarray]


class SGD:
    """Plain gradient descent on mini-batches."""

    def __init__(self, lr: float = 0.1):
        self.lr = lr

    def step(self, params: Arrays, grads: Arrays) -> None:
        for p, g in zip(params, grads, strict=True):
            p -= self.lr * g


class Adam:
    """Bias-corrected moving averages of the gradient and its square."""

    def __init__(self, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m: Arrays | None = None
        self.v: Arrays | None = None

    def step(self, params: Arrays, grads: Arrays) -> None:
        if self.m is None or self.v is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        for p, g, m, v in zip(params, grads, self.m, self.v, strict=True):
            # Only the current averages are stored, not the whole history.
            m += (1 - self.beta1) * (g - m)
            v += (1 - self.beta2) * (g**2 - v)
            m_hat = m / (1 - self.beta1**self.t)
            v_hat = v / (1 - self.beta2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
