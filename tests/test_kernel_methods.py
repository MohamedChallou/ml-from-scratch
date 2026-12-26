import numpy as np
from sklearn.datasets import make_blobs, make_moons
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import polynomial_kernel as sk_polynomial
from sklearn.metrics.pairwise import rbf_kernel as sk_rbf
from sklearn.svm import SVC

from ml_from_scratch.kernel_logistic import (
    KernelLogisticRegression,
    linear_kernel,
    polynomial_kernel,
    rbf_kernel,
)
from ml_from_scratch.linear_svm import LinearSVM


def test_kernels_match_scikit_learn():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(6, 3)), rng.normal(size=(4, 3))
    np.testing.assert_allclose(rbf_kernel(0.7)(A, B), sk_rbf(A, B, gamma=0.7))
    np.testing.assert_allclose(
        polynomial_kernel(3, gamma=0.5, offset=2)(A, B),
        sk_polynomial(A, B, degree=3, gamma=0.5, coef0=2),
    )


def test_objective_decreases_in_every_step():
    X, y = make_moons(80, noise=0.2, random_state=0)
    model = KernelLogisticRegression(rbf_kernel(2.0), lam=0.1, n_iter=300).fit(X, y)
    assert np.all(np.diff(model.history) <= 1e-9)


def test_linear_kernel_equals_logistic_regression():
    X, y = make_blobs(120, centers=2, cluster_std=3.0, random_state=2)
    ours = KernelLogisticRegression(linear_kernel, lam=1.0, n_iter=20000).fit(X, y)
    # scikit-learn's default penalty strength equals lam=1.
    # A constant column reproduces the regularised bias that comes from "kernel + 1".
    with_bias = np.c_[X, np.ones(len(X))]
    reference = LogisticRegression(fit_intercept=False, tol=1e-10).fit(with_bias, y)
    np.testing.assert_allclose(
        ours.predict_proba(X), reference.predict_proba(with_bias)[:, 1], atol=1e-3
    )


def test_svm_gets_close_to_the_exact_solution():
    X, y = make_blobs(200, centers=2, cluster_std=2.0, random_state=1)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    lam = 0.05
    ours = LinearSVM(lam, n_iter=50000).fit(X, y)
    exact = SVC(kernel="linear", C=1 / (lam * len(y)), tol=1e-8).fit(X, y)
    reference = LinearSVM(lam)
    reference.w, reference.b = exact.coef_[0], exact.intercept_[0]
    assert ours.objective(X, y) < 1.02 * reference.objective(X, y)
