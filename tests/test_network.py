import copy

import numpy as np
import pytest
from sklearn.datasets import make_moons

from ml_from_scratch.initializers import he, lsuv, orthogonal
from ml_from_scratch.network import MLP
from ml_from_scratch.optimizers import SGD, Adam


def test_backpropagation_matches_numerical_gradient():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(12, 3)), rng.integers(4, size=12)
    model = MLP([3, 7, 5, 4])
    model.initialize(X)
    for param, grad in zip(model.params, model.gradients(X, y), strict=True):
        numerical = np.zeros_like(param)
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + 1e-6
            upper = model.loss(X, y)
            param[index] = original - 1e-6
            lower = model.loss(X, y)
            param[index] = original
            numerical[index] = (upper - lower) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-7)


def test_sgd_follows_its_update_rule():
    params = [np.ones(2)]
    optimizer = SGD(0.1)
    for g in ([2.0, -4.0], [1.0, 1.0]):
        optimizer.step(params, [np.array(g)])
    np.testing.assert_allclose(params[0], [0.7, 1.3])


def test_adam_matches_values_computed_from_the_formula():
    params = [np.ones(2)]
    optimizer = Adam(0.1)
    for g in ([2.0, -4.0], [1.0, 1.0], [-3.0, 0.5]):
        optimizer.step(params, [np.array(g)])
    np.testing.assert_allclose(params[0], [0.8149797170, 1.1752746288])


def test_initializers_have_the_promised_statistics():
    sizes = [100, 400, 50, 10]
    rng = np.random.default_rng(0)
    for W, fan_in in zip(he(sizes, rng), sizes[:-1], strict=True):
        assert W.std() == pytest.approx(np.sqrt(2 / fan_in), rel=0.1)
    for W in orthogonal(sizes, rng):
        small = W @ W.T if W.shape[0] <= W.shape[1] else W.T @ W
        np.testing.assert_allclose(small, np.eye(len(small)), atol=1e-10)
    h = X = rng.normal(size=(300, 100))
    for W in lsuv(sizes, rng, X)[:-1]:
        h = np.maximum(0, h @ W)
        assert h.std() == pytest.approx(1)


def test_training_does_not_change_the_initial_arrays_of_other_models():
    X, y = make_moons(60, random_state=0)
    a = MLP([2, 8, 2], seed=5).fit(X, y, Adam(0.02), epochs=5)
    before = copy.deepcopy(a.params)
    MLP([2, 8, 2], seed=5).fit(X, y, Adam(0.02), epochs=5)
    for p, q in zip(a.params, before, strict=True):
        np.testing.assert_array_equal(p, q)
