"""Stratified splits, standardisation and cross-validation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


def stratified_split(y: np.ndarray, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Shuffled training and test indices, both with the class distribution of the full data."""
    rng = np.random.default_rng(seed)
    train, test = [], []
    for c in np.unique(y):
        rows = rng.permutation(np.flatnonzero(y == c))
        n_test = round(test_size * len(rows))
        test.append(rows[:n_test])
        train.append(rows[n_test:])
    return rng.permutation(np.concatenate(train)), rng.permutation(np.concatenate(test))


def standardize(X_train: np.ndarray, X_other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale both arrays with the mean and standard deviation of the training data."""
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std = np.where(std > 0, std, 1)
    return (X_train - mean) / std, (X_other - mean) / std


def cross_val_accuracy(
    make_model: Callable, X: np.ndarray, y: np.ndarray, k: int = 5, seed: int = 0
) -> float:
    """Mean k-fold accuracy, used to choose hyperparameters.

    The result of a single split depends too much on that split. Here every fold is the
    validation set once, and the k results are averaged. Features are standardised per fold.
    """
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), k)
    scores = []
    for i, val in enumerate(folds):
        train = np.concatenate(folds[:i] + folds[i + 1 :])
        X_train, X_val = standardize(X[train], X[val])
        scores.append(np.mean(make_model().fit(X_train, y[train]).predict(X_val) == y[val]))
    return float(np.mean(scores))
