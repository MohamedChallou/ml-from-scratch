"""Kernel functions and L2-regularised kernel logistic regression."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

Kernel = Callable[[np.ndarray, np.ndarray], np.ndarray]


def linear_kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A @ B.T


def polynomial_kernel(degree: int = 2, gamma: float = 1.0, offset: float = 1.0) -> Kernel:
    return lambda A, B: (gamma * A @ B.T + offset) ** degree


def rbf_kernel(gamma: float = 1.0) -> Kernel:
    def kernel(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # Squared length per row, as a column for A and a row for B, gives every pair (i, j).
        squared = (A**2).sum(axis=1)[:, None] + (B**2).sum(axis=1) - 2 * A @ B.T
        return np.exp(-gamma * np.maximum(squared, 0))  # rounding can give tiny negatives

    return kernel


def sigmoid(s: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0, -s))


class KernelLogisticRegression:
    """Logistic regression in the feature space of a kernel, with labels 0 and 1.

    Adding 1 to the kernel gives the model a (regularised) bias. Training is gradient descent
    on the feature-space weights, written in terms of the dual coefficients `alpha`.

    The model behaves as if the data were projected into a higher dimension, without ever
    computing that projection. `alpha[i]` says how strongly, and in which direction, training
    point i influences a prediction: if x is similar to a point with alpha > 0, it is pushed
    towards class 1, with alpha < 0 towards class 0.
    """

    def __init__(self, kernel: Kernel = linear_kernel, lam: float = 1.0, n_iter: int = 1000):
        self.kernel = kernel
        self.lam = lam
        self.n_iter = n_iter

    def fit(self, X: np.ndarray, y: np.ndarray) -> KernelLogisticRegression:
        self.X = X
        K = self.kernel(X, X) + 1
        # 1 / (upper bound on the curvature) guarantees that every step lowers the objective.
        step = 1 / (np.linalg.eigvalsh(K)[-1] / 4 + self.lam)
        self.alpha = np.zeros(len(y))
        self.history = []
        for _ in range(self.n_iter):
            scores = K @ self.alpha
            self.history.append(self._objective(scores, y))
            self.alpha -= step * (sigmoid(scores) - y + self.lam * self.alpha)
        return self

    def _objective(self, scores: np.ndarray, y: np.ndarray) -> float:
        log_loss = np.logaddexp(0, scores) - y * scores
        return float(log_loss.sum() + self.lam / 2 * self.alpha @ scores)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probability of class 1, based on the similarity of X to the training points."""
        return sigmoid((self.kernel(X, self.X) + 1) @ self.alpha)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)
