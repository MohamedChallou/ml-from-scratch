"""Optimisers and weight initialisation for a deep, narrow network on the two-spirals task."""

import matplotlib.pyplot as plt
import numpy as np
from common import AQUA, BLUE, ORANGE, YELLOW, save

from ml_from_scratch.initializers import he, lsuv, orthogonal, small_normal
from ml_from_scratch.network import MLP
from ml_from_scratch.optimizers import SGD, AdaGrad, Adam

SIZES = [2, 16, 16, 16, 2]
EPOCHS = 60
TUNING_SEEDS = range(100, 105)  # learning rates are chosen on other seeds than reported
SEEDS = range(20)
LEARNING_RATES = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
OPTIMIZERS = {
    "SGD": lambda lr: SGD(lr),
    "Momentum": lambda lr: SGD(lr, momentum=0.9),
    "AdaGrad": lambda lr: AdaGrad(lr),
    "Adam": lambda lr: Adam(lr),
}
INITIALIZERS = {
    "N(0, 0.1²)": small_normal,
    "He": he,
    "Orthogonal": orthogonal,
    "LSUV": lsuv,
}


def spirals(n_per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaved spiral arms with noisy angles."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n_per_class)
    radius = np.tile(np.linspace(0, 1, n_per_class), 2)
    angle = 4 * (radius + y) + rng.normal(0, 0.2, 2 * n_per_class)
    return np.c_[radius * np.sin(angle), radius * np.cos(angle)], y


def run(init, optimizer, seed: int) -> tuple[list[float], float]:
    """Train on fresh data; return the validation loss curve and the final accuracy."""
    X, y = spirals(400, seed)
    X_val, y_val = spirals(500, 10_000 + seed)
    model = MLP(SIZES, init=init, seed=seed)
    model.fit(X, y, optimizer, epochs=EPOCHS, validation=(X_val, y_val))
    return model.history["val_loss"], float(np.mean(model.predict(X_val) == y_val))


def main() -> None:
    curves, numbers = {}, {}
    for opt_name, make in OPTIMIZERS.items():
        for init_name, init in INITIALIZERS.items():
            # Every combination gets its own learning rate, otherwise the comparison is unfair.
            tuning = {
                lr: np.mean([run(init, make(lr), s)[0][-1] for s in TUNING_SEEDS])
                for lr in LEARNING_RATES
            }
            lr = min(tuning, key=tuning.get)
            results = [run(init, make(lr), s) for s in SEEDS]
            accuracies = np.array([r[1] for r in results])
            curves[opt_name, init_name] = np.array([r[0] for r in results])
            numbers[f"{opt_name} | {init_name}"] = {
                "learning_rate": lr,
                "accuracy_mean": round(float(accuracies.mean()), 4),
                "accuracy_std": round(float(accuracies.std()), 4),
                "accuracy_min": round(float(accuracies.min()), 4),
                "loss_mean": round(float(curves[opt_name, init_name][:, -1].mean()), 4),
            }
            print(opt_name, init_name, numbers[f"{opt_name} | {init_name}"], flush=True)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    epochs = np.arange(1, EPOCHS + 1)
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    panels = [
        ("Optimisers (He initialisation)", [(o, "He", o) for o in OPTIMIZERS]),
        ("Initialisation with plain SGD", [("SGD", i, i) for i in INITIALIZERS]),
        ("Initialisation with Adam", [("Adam", i, i) for i in INITIALIZERS]),
    ]
    for ax, (title, series) in zip(axes, panels, strict=True):
        for color, (opt, init_name, label) in zip(colors, series, strict=True):
            ax.plot(epochs, curves[opt, init_name].mean(axis=0), color=color, label=label)
        ax.set(title=title, xlabel="Epoch", ylim=(0, 0.75))
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Validation loss (mean of 20 runs)")
    save("training", fig, numbers)


if __name__ == "__main__":
    main()
