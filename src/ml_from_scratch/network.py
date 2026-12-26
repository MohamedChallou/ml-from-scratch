"""Fully connected network with hand-written backpropagation."""

from __future__ import annotations

import numpy as np

from .initializers import he
from .optimizers import Adam


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class MLP:
    """ReLU network with a softmax output.

    `params` alternates weights and biases: [W1, b1, W2, b2, ...].
    """

    def __init__(self, sizes: list[int], init=he, seed: int = 0):
        self.sizes = sizes
        self.init = init
        self.rng = np.random.default_rng(seed)
        self.params: list[np.ndarray] = []

    def initialize(self, X: np.ndarray) -> None:
        """Draw the weights. Only LSUV looks at the data `X`."""
        weights = self.init(self.sizes, self.rng, X)
        self.params = [p for W in weights for p in (W, np.zeros(W.shape[1]))]

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Return class probabilities and the input of every layer."""
        inputs = [X]
        for W, b in zip(self.params[:-2:2], self.params[1:-2:2], strict=True):
            inputs.append(np.maximum(0, inputs[-1] @ W + b))
        W, b = self.params[-2:]
        return softmax(inputs[-1] @ W + b), inputs

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean cross-entropy."""
        return float(-np.log(self.predict_proba(X)[np.arange(len(y)), y] + 1e-12).mean())

    def gradients(self, X: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
        """Gradient of the loss for every entry of `params`."""
        delta, inputs = self.forward(X)
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        grads: list[np.ndarray] = []
        for layer in reversed(range(len(inputs))):
            grads = [inputs[layer].T @ delta, delta.sum(axis=0), *grads]
            if layer > 0:
                # The ReLU output is positive exactly where its derivative is 1.
                delta = delta @ self.params[2 * layer].T * (inputs[layer] > 0)
        return grads

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        optimizer=None,
        epochs: int = 100,
        batch_size: int = 64,
        validation: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> MLP:
        """Mini-batch training. `history` records the loss after every epoch."""
        optimizer = optimizer or Adam()
        self.initialize(X)
        self.history = {"train_loss": [], "val_loss": []}
        for _ in range(epochs):
            order = self.rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                batch = order[start : start + batch_size]
                optimizer.step(self.params, self.gradients(X[batch], y[batch]))
            self.history["train_loss"].append(self.loss(X, y))
            if validation is not None:
                self.history["val_loss"].append(self.loss(*validation))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
