"""Fully connected network with hand-written backpropagation, dropout and L1/L2 penalties."""

from __future__ import annotations

import copy

import numpy as np

from .initializers import he
from .optimizers import Adam


def softmax(logits: np.ndarray) -> np.ndarray:
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


class MLP:
    """ReLU network with a softmax output.

    `params` alternates weights and biases: [W1, b1, W2, b2, ...]. Penalties apply to the
    weights only: l1 * sum(|w|) + l2 * sum(w^2).
    """

    def __init__(
        self,
        sizes: list[int],
        init=he,
        dropout: float = 0.0,
        l1: float = 0.0,
        l2: float = 0.0,
        seed: int = 0,
    ):
        self.sizes = sizes
        self.init = init
        self.dropout = dropout
        self.l1 = l1
        self.l2 = l2
        self.rng = np.random.default_rng(seed)
        self.params: list[np.ndarray] = []

    def initialize(self, X: np.ndarray) -> None:
        """Draw the weights. Only LSUV looks at the data `X`."""
        weights = self.init(self.sizes, self.rng, X)
        self.params = [p for W in weights for p in (W, np.zeros(W.shape[1]))]

    def forward(self, X: np.ndarray, training: bool = False) -> tuple[np.ndarray, list, list]:
        """Return class probabilities, the input of every layer and the dropout masks."""
        inputs, masks, h = [X], [], X
        n_layers = len(self.params) // 2
        for layer in range(n_layers):
            z = h @ self.params[2 * layer] + self.params[2 * layer + 1]
            if layer == n_layers - 1:
                break
            mask = (z > 0).astype(float)  # derivative of ReLU
            if training and self.dropout > 0:
                # Inverted dropout: scaling during training leaves prediction unchanged.
                mask *= (self.rng.random(z.shape) >= self.dropout) / (1 - self.dropout)
            h = z * mask
            inputs.append(h)
            masks.append(mask)
        return softmax(z), inputs, masks

    def loss(self, X: np.ndarray, y: np.ndarray, penalty: bool = False) -> float:
        value = -np.log(self.predict_proba(X)[np.arange(len(y)), y] + 1e-12).mean()
        if penalty:
            value += sum(
                self.l1 * np.abs(W).sum() + self.l2 * (W**2).sum() for W in self.params[::2]
            )
        return float(value)

    def gradients(self, X: np.ndarray, y: np.ndarray, training: bool = True) -> list[np.ndarray]:
        """Gradient of the penalised loss for every entry of `params`."""
        probs, inputs, masks = self.forward(X, training)
        delta = probs
        delta[np.arange(len(y)), y] -= 1
        delta /= len(y)
        grads: list[np.ndarray] = []
        for layer in reversed(range(len(inputs))):
            W = self.params[2 * layer]
            dW = inputs[layer].T @ delta + self.l1 * np.sign(W) + 2 * self.l2 * W
            grads = [dW, delta.sum(axis=0), *grads]
            if layer > 0:
                delta = delta @ W.T * masks[layer - 1]
        return grads

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        optimizer=None,
        epochs: int = 100,
        batch_size: int = 64,
        validation: tuple[np.ndarray, np.ndarray] | None = None,
        patience: int | None = None,
    ) -> MLP:
        """Mini-batch training. With `patience`, stop early and restore the best weights."""
        if patience is not None and validation is None:
            raise ValueError("early stopping needs validation data")
        optimizer = optimizer or Adam()
        self.initialize(X)
        self.history = {"train_loss": [], "val_loss": []}
        best_loss, best_params, waited = np.inf, self.params, 0
        for _ in range(epochs):
            order = self.rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                batch = order[start : start + batch_size]
                optimizer.step(self.params, self.gradients(X[batch], y[batch]))
            self.history["train_loss"].append(self.loss(X, y))
            if validation is None:
                continue
            val_loss = self.loss(*validation)
            self.history["val_loss"].append(val_loss)
            if patience is None:
                continue
            if val_loss < best_loss:
                best_loss, best_params, waited = val_loss, copy.deepcopy(self.params), 0
            else:
                waited += 1
                if waited >= patience:
                    break
        if patience is not None:
            self.params = best_params
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
