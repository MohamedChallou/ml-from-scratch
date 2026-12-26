"""Linear support vector machine trained with Pegasos."""

from __future__ import annotations

import numpy as np


class LinearSVM:
    """Soft-margin SVM: minimises lam/2 * ||w||^2 + mean(max(0, 1 - y * f(x))).

    Pegasos (Shalev-Shwartz et al., 2007) is stochastic subgradient descent with the step
    size 1 / (lam * t). The bias is not regularised. Labels are 0 and 1.

    How to read the margin m = y * f(x) of an example (y = -1 or +1):
      m < 0       wrong side of the boundary
      0 < m < 1   correct, but inside the margin, so it is still penalised
      m >= 1      correct and outside the margin, no loss

    A large ||w|| means a small margin: small changes in the features can then flip the
    prediction. The L2 term penalises this, and `lam` sets how strongly.
    """

    def __init__(self, lam: float = 0.01, n_iter: int = 5000, seed: int = 0):
        self.lam = lam
        self.n_iter = n_iter
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> LinearSVM:
        sign = np.where(y == 1, 1.0, -1.0)
        order = np.random.default_rng(self.seed).integers(len(y), size=self.n_iter)
        self.w, self.b = np.zeros(X.shape[1]), 0.0
        for t, i in enumerate(order, start=1):
            # Shrinking steps damp the noise from picking random points.
            step = 1 / (self.lam * t)
            violated = sign[i] * (X[i] @ self.w + self.b) < 1  # uses the weights before the update
            self.w *= 1 - step * self.lam  # always: shrink
            if violated:  # only then: move towards classifying this point correctly
                self.w += step * sign[i] * X[i]
                self.b += step * sign[i]
        return self

    def objective(self, X: np.ndarray, y: np.ndarray) -> float:
        margins = np.where(y == 1, 1.0, -1.0) * self.decision_function(X)
        return float(self.lam / 2 * self.w @ self.w + np.maximum(0, 1 - margins).mean())

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)
