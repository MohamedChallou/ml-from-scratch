"""Dropout, L1, L2 and early stopping for a network that overfits 100 noisy points."""

import matplotlib.pyplot as plt
import numpy as np
from common import BLUE, INK, save
from sklearn.datasets import make_moons

from ml_from_scratch.network import MLP
from ml_from_scratch.optimizers import Adam

SIZES = [2, 64, 64, 2]
EPOCHS = 400
TUNING_SEEDS = range(100, 105)  # strengths are chosen on other seeds than reported
SEEDS = range(20)
METHODS = {
    "None": [{}],
    "Dropout": [{"dropout": p} for p in (0.1, 0.3, 0.5, 0.7)],
    "L1": [{"l1": s} for s in (3e-4, 1e-3, 3e-3, 1e-2)],
    "L2": [{"l2": s} for s in (3e-4, 1e-3, 3e-3, 1e-2)],
    "Early stopping": [{"patience": p} for p in (10, 30)],
}


def run(options: dict, seed: int) -> dict:
    """Train on 100 points; the 100 validation points are only used for early stopping."""
    X, y = make_moons(2200, noise=0.35, random_state=seed)
    train, val, test = slice(0, 100), slice(100, 200), slice(200, None)
    options = dict(options)
    patience = options.pop("patience", None)
    model = MLP(SIZES, seed=seed, **options)
    model.fit(
        X[train],
        y[train],
        Adam(0.01),
        epochs=EPOCHS,
        batch_size=32,
        validation=(X[val], y[val]),
        patience=patience,
    )
    return {
        "model": model,
        "val_loss": model.loss(X[val], y[val]),
        "train_accuracy": float(np.mean(model.predict(X[train]) == y[train])),
        "test_accuracy": float(np.mean(model.predict(X[test]) == y[test])),
        "test_loss": model.loss(X[test], y[test]),
        "epochs": len(model.history["train_loss"]),
    }


def main() -> None:
    numbers, chosen, losses = {}, {}, {}
    for name, grid in METHODS.items():
        tuning = [np.mean([run(o, s)["val_loss"] for s in TUNING_SEEDS]) for o in grid]
        chosen[name] = grid[int(np.argmin(tuning))]
        runs = [run(chosen[name], s) for s in SEEDS]
        losses[name] = np.array([r["test_loss"] for r in runs])
        numbers[name] = {"setting": chosen[name]} | {
            key: {
                "mean": round(float(np.mean([r[key] for r in runs])), 4),
                "std": round(float(np.std([r[key] for r in runs])), 4),
            }
            for key in ("train_accuracy", "test_accuracy", "test_loss", "epochs")
        }
        numbers[name]["lower_test_loss_than_none"] = int(np.sum(losses[name] < losses["None"]))
        print(name, numbers[name], flush=True)

    seed = SEEDS[0]
    X, y = make_moons(2200, noise=0.35, random_state=seed)
    xx, yy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.6, 2, 250))
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), sharey=True, layout="constrained")
    for ax, name in zip(axes, METHODS, strict=True):
        result = run(chosen[name], seed)
        p = result["model"].predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, p, levels=np.linspace(0, 1, 11), cmap="RdBu", alpha=0.7)
        ax.contour(xx, yy, p, levels=[0.5], colors=INK, linewidths=1.5)
        for c, marker, color in [(0, "o", "#d1495b"), (1, "s", BLUE)]:
            points = X[:100][y[:100] == c]
            ax.scatter(*points.T, s=22, marker=marker, color=color, edgecolor="white", lw=0.6)
        title = "No regularisation" if name == "None" else name
        ax.set_title(f"{title}\ntest accuracy {100 * result['test_accuracy']:.1f} %")
        ax.grid(False)
        ax.set(xticks=[], yticks=[])
    save("regularization", fig, numbers)


if __name__ == "__main__":
    main()
