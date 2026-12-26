"""Do kernels pay off on small radar data? Nested cross-validation on 20 random splits."""

import hashlib
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, MUTED, save

from ml_from_scratch.kernel_logistic import KernelLogisticRegression, linear_kernel, rbf_kernel
from ml_from_scratch.linear_svm import LinearSVM
from ml_from_scratch.model_selection import cross_val_accuracy, standardize, stratified_split

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/ionosphere.csv"
SHA256 = "fd6dd7864b55d56dac0a1e6e24af9ccc35bf2555ac79af8ab9f3d1daa065ab83"
CSV = Path(__file__).resolve().parents[1] / "data" / "ionosphere.csv"
SPLITS = 20


def load_ionosphere() -> tuple[np.ndarray, np.ndarray]:
    """351 radar returns with 33 non-constant features; class 1 means "good"."""
    if not CSV.exists():
        CSV.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, CSV)
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{CSV} differs from the file used here; delete it and try again")
    rows = np.genfromtxt(CSV, delimiter=",", dtype=str)
    X, y = rows[:, :-1].astype(float), (rows[:, -1] == "g").astype(int)
    return X[:, X.std(axis=0) > 0], y


def candidates(n_features: int) -> dict[str, list]:
    """Model factories per method; cross-validation picks one of each list."""
    lams = [0.01, 0.1, 1.0, 10.0]
    gammas = np.array([0.1, 0.3, 1.0, 3.0, 10.0]) / n_features
    return {
        "Linear SVM": [lambda lam=lam: LinearSVM(lam) for lam in [1e-4, 1e-3, *lams[:3]]],
        "Logistic regression": [
            lambda lam=lam: KernelLogisticRegression(linear_kernel, lam) for lam in lams
        ],
        "RBF kernel logistic regression": [
            lambda lam=lam, g=g: KernelLogisticRegression(rbf_kernel(g), lam)
            for g in gammas
            for lam in lams
        ],
    }


def main() -> None:
    X, y = load_ionosphere()
    accuracy = {name: [] for name in ["Majority class", *candidates(X.shape[1])]}
    for seed in range(SPLITS):
        dev, test = stratified_split(y, test_size=0.2, seed=seed)
        Z_dev, Z_test = standardize(X[dev], X[test])
        accuracy["Majority class"].append(np.mean(y[test] == np.bincount(y[dev]).argmax()))
        for name, factories in candidates(X.shape[1]).items():
            scores = [cross_val_accuracy(f, X[dev], y[dev], seed=seed) for f in factories]
            model = factories[int(np.argmax(scores))]().fit(Z_dev, y[dev])
            accuracy[name].append(np.mean(model.predict(Z_test) == y[test]))
        print(f"split {seed + 1}/{SPLITS} done", flush=True)

    kernel = np.array(accuracy["RBF kernel logistic regression"])
    linear = np.array(accuracy["Logistic regression"])
    numbers = {
        name: {
            "mean": round(float(np.mean(a)), 4),
            "std": round(float(np.std(a)), 4),
            "min": round(float(np.min(a)), 4),
            "max": round(float(np.max(a)), 4),
        }
        for name, a in accuracy.items()
    }
    numbers["test_points_per_split"] = len(test)
    numbers["kernel_vs_logistic_regression"] = {
        "better": int(np.sum(kernel > linear)),
        "equal": int(np.sum(kernel == linear)),
        "worse": int(np.sum(kernel < linear)),
    }

    fig, ax = plt.subplots(figsize=(8.5, 3.2), layout="constrained")
    names = list(accuracy)[1:]
    jitter = np.random.default_rng(0).uniform(-0.16, 0.16, SPLITS)
    for row, name in enumerate(names):
        values = 100 * np.array(accuracy[name])
        ax.scatter(values, row + jitter, s=36, color=BLUE, alpha=0.45, lw=0)
        ax.plot([values.mean()] * 2, [row - 0.3, row + 0.3], color="#191919", lw=2.5)
        ax.annotate(f"{values.mean():.1f} %", (values.mean(), row - 0.34), ha="center", va="bottom")
    ax.set_yticks(range(len(names)), names, color="#191919")
    ax.set_ylim(len(names) - 0.5, -0.65)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"Test accuracy in % (one dot per split, {len(test)} test points; line: mean)")
    ax.tick_params(axis="x", colors=MUTED)
    save("ionosphere", fig, numbers)


if __name__ == "__main__":
    main()
