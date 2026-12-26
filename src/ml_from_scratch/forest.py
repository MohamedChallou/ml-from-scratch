"""Decision tree (information gain) and random forest."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Node:
    """Inner node with a test `x[feature] <= threshold`, or a leaf if `feature` is None."""

    prediction: int
    feature: int | None = None
    threshold: float = 0.0
    left: Node | None = None
    right: Node | None = None


def entropy(counts: np.ndarray) -> np.ndarray:
    """Entropy in bits of class counts along the last axis; empty nodes have entropy 0."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)
    log_p = np.log2(p, out=np.zeros_like(p), where=p > 0)
    return -(p * log_p).sum(axis=-1)


def best_split(
    X: np.ndarray, y: np.ndarray, features: np.ndarray, n_classes: int
) -> tuple[int, float, float] | None:
    """Return (feature, threshold, information gain) of the best split, None if there is none.

    Each feature is sorted once. Cumulative class counts then give the entropy of both sides
    for every threshold at the same time.
    """
    n = len(y)
    one_hot = np.eye(n_classes)[y]
    parent = entropy(one_hot.sum(axis=0))
    best = None
    for j in features:
        order = np.argsort(X[:, j], kind="stable")
        values = X[order, j]
        cuts = np.flatnonzero(values[:-1] < values[1:])  # split after these positions
        if len(cuts) == 0:
            continue
        counts = np.cumsum(one_hot[order], axis=0)
        left, right = counts[cuts], counts[-1] - counts[cuts]
        n_left = cuts + 1
        children = (n_left * entropy(left) + (n - n_left) * entropy(right)) / n
        k = int(np.argmin(children))
        gain = float(parent - children[k])
        if best is None or gain > best[2]:
            best = int(j), float((values[cuts[k]] + values[cuts[k] + 1]) / 2), gain
    return best


class DecisionTree:
    """Classification tree. `max_features` random features are considered at every split."""

    def __init__(self, max_features: int | None = None, max_depth: int | None = None, seed=0):
        self.max_features = max_features
        self.max_depth = max_depth
        self.rng = np.random.default_rng(seed)

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int | None = None) -> DecisionTree:
        self.n_classes = n_classes or int(y.max()) + 1
        self.root = self._grow(X, y, depth=0)
        return self

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        # Without minlength, bincount only counts up to the largest class present in this node.
        counts = np.bincount(y, minlength=self.n_classes)
        node = Node(prediction=int(np.argmax(counts)))
        if counts.max() == len(y) or depth == self.max_depth:
            return node
        d = X.shape[1]
        features = self.rng.choice(d, size=self.max_features or d, replace=False)
        split = best_split(X, y, features, self.n_classes)
        if split is None:  # all examples have identical feature values, so no split is possible
            return node
        node.feature, node.threshold, _ = split
        left = X[:, node.feature] <= node.threshold
        node.left = self._grow(X[left], y[left], depth + 1)
        node.right = self._grow(X[~left], y[~left], depth + 1)
        return node  # each call returns the root of its subtree, which links the whole tree

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=int)
        stack = [(self.root, np.arange(len(X)))]
        while stack:  # move whole groups of rows down the tree instead of one row at a time
            node, rows = stack.pop()
            if node.feature is None:
                out[rows] = node.prediction
                continue
            left = X[rows, node.feature] <= node.threshold
            stack.append((node.left, rows[left]))
            stack.append((node.right, rows[~left]))
        return out


class RandomForest:
    """Majority vote of trees grown on bootstrap samples.

    `max_features` is "sqrt" (random forest), None (all features, i.e. bagging) or a number.
    """

    def __init__(self, n_trees: int = 100, max_features: int | str | None = "sqrt", seed: int = 0):
        self.n_trees = n_trees
        self.max_features = max_features
        self.seed = seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> RandomForest:
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        m = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else self.max_features
        self.n_classes = int(y.max()) + 1
        self.trees = []
        for _ in range(self.n_trees):
            # Every tree gets its own bootstrap sample and draws new features at every split.
            # This randomness decorrelates the trees and reduces overfitting.
            sample = rng.integers(n, size=n)
            tree = DecisionTree(max_features=m, seed=rng)
            self.trees.append(tree.fit(X[sample], y[sample], self.n_classes))
        return self

    def tree_predictions(self, X: np.ndarray) -> np.ndarray:
        """Predictions of every tree, shape (n_trees, len(X))."""
        return np.stack([tree.predict(X) for tree in self.trees])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return majority_vote(self.tree_predictions(X), self.n_classes)


def majority_vote(votes: np.ndarray, n_classes: int) -> np.ndarray:
    """Most frequent class in every column of `votes` (ties go to the smaller class)."""
    # One row of votes per tree, one column per point: count the votes for class c in each column.
    return np.argmax([(votes == c).sum(axis=0) for c in range(n_classes)], axis=0)
