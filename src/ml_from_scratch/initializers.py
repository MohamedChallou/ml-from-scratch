"""Weight initialisation for ReLU networks.

Every function takes the layer sizes, a random generator and training data, and returns one
weight matrix of shape (fan_in, fan_out) per layer.
"""

from __future__ import annotations

import numpy as np


def small_normal(sizes: list[int], rng: np.random.Generator, X=None) -> list[np.ndarray]:
    """Naive baseline: N(0, 0.1^2) in every layer."""
    return [0.1 * rng.normal(size=s) for s in zip(sizes[:-1], sizes[1:], strict=True)]


def he(sizes: list[int], rng: np.random.Generator, X=None) -> list[np.ndarray]:
    """He et al. (2015): variance 2 / fan_in, using the fan-in of each layer.

    Each layer has fan_out neurons with fan_in inputs each, so it needs fan_in * fan_out weights.
    """
    return [
        rng.normal(size=(fan_in, fan_out)) * np.sqrt(2 / fan_in)
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True)
    ]


def orthogonal(sizes: list[int], rng: np.random.Generator, X=None) -> list[np.ndarray]:
    """Orthonormal rows or columns (whichever are fewer), from the SVD of a random matrix."""
    weights = []
    for shape in zip(sizes[:-1], sizes[1:], strict=True):
        # full_matrices=False: U or Vt then has exactly the shape (fan_in, fan_out).
        U, _, Vt = np.linalg.svd(rng.normal(size=shape), full_matrices=False)
        weights.append(U if U.shape == shape else Vt)
    return weights


def lsuv(sizes: list[int], rng: np.random.Generator, X: np.ndarray) -> list[np.ndarray]:
    """LSUV, after Mishkin and Matas (2015): orthogonal weights rescaled layer by layer.

    Each hidden layer is divided by the standard deviation of its ReLU output on `X`. The
    paper normalises the output before the activation; this follows the course variant.
    """
    weights = orthogonal(sizes, rng)
    h = X
    for i, W in enumerate(weights[:-1]):
        out = np.maximum(0, h @ W)
        std = out.std() + 1e-8
        weights[i], h = W / std, out / std
    return weights
