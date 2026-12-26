import copy

import numpy as np
import pytest
from sklearn.datasets import make_moons

from ml_from_scratch.initializers import he, lsuv, orthogonal
from ml_from_scratch.network import MLP
from ml_from_scratch.optimizers import SGD, AdaGrad, Adam


@pytest.mark.parametrize("options", [{}, {"l1": 0.01, "l2": 0.02}, {"dropout": 0.4}])
def test_backpropagation_matches_numerical_gradient(options):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(12, 3)), rng.integers(4, size=12)
    model = MLP([3, 7, 5, 4], **options)
    model.initialize(X)

    def loss():
        model.rng = np.random.default_rng(1)  # the same dropout masks in every call
        probs = model.forward(X, training=True)[0]
        data = -np.log(probs[np.arange(len(y)), y]).mean()
        return data + sum(
            model.l1 * np.abs(W).sum() + model.l2 * (W**2).sum() for W in model.params[::2]
        )

    model.rng = np.random.default_rng(1)
    for param, grad in zip(model.params, model.gradients(X, y), strict=True):
        numerical = np.zeros_like(param)
        for index in np.ndindex(param.shape):
            original = param[index]
            param[index] = original + 1e-6
            upper = loss()
            param[index] = original - 1e-6
            lower = loss()
            param[index] = original
            numerical[index] = (upper - lower) / 2e-6
        np.testing.assert_allclose(grad, numerical, atol=1e-7)


def test_dropout_only_acts_during_training_and_keeps_the_scale():
    model = MLP([2, 20000, 2], dropout=0.3)
    X = np.ones((1, 2))
    model.initialize(X)
    np.testing.assert_array_equal(model.predict_proba(X), model.predict_proba(X))
    hidden = model.forward(X)[1][1]
    dropped = model.forward(X, training=True)[1][1]
    assert np.mean(dropped[hidden > 0] == 0) == pytest.approx(0.3, abs=0.02)
    assert dropped.mean() == pytest.approx(hidden.mean(), rel=0.03)


def test_early_stopping_restores_the_best_weights():
    X, y = make_moons(80, noise=0.4, random_state=0)
    model = MLP([2, 50, 2]).fit(
        X[:40], y[:40], Adam(0.05), epochs=500, validation=(X[40:], y[40:]), patience=20
    )
    history = model.history["val_loss"]
    assert len(history) < 500
    assert model.loss(X[40:], y[40:]) == pytest.approx(min(history))


def test_optimizers_follow_their_update_rules():
    gradients = [np.array([2.0, -4.0]), np.array([1.0, 1.0])]
    expected = {
        SGD(0.1): [0.7, 1.3],
        SGD(0.1, momentum=0.5): [0.6, 1.5],
        AdaGrad(0.1): [0.9 - 0.1 / 5**0.5, 1.1 - 0.1 / 17**0.5],
    }
    for optimizer, target in expected.items():
        params = [np.ones(2)]
        for g in gradients:
            optimizer.step(params, [g])
        np.testing.assert_allclose(params[0], target)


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
