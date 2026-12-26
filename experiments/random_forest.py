"""Why does a random forest beat a single tree? Handwritten digits, ten random splits."""

from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from common import AQUA, BLUE, MUTED, ORANGE, save
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier

from ml_from_scratch.forest import DecisionTree, RandomForest, majority_vote
from ml_from_scratch.model_selection import stratified_split

SEEDS = range(10)
N_TREES = 100
TREE_COUNTS = [1, 2, 5, 10, 20, 50, 100]
FEATURE_COUNTS = [1, 2, 4, 8, 16, 32, 64]  # 8 = sqrt(64): random forest, 64: bagging


def pairwise_agreement(votes: np.ndarray) -> float:
    """How often two different trees predict the same class."""
    n = len(votes)
    counts = np.stack([(votes == c).sum(axis=0) for c in range(10)])
    return float(((counts * (counts - 1)).sum(axis=0) / (n * (n - 1))).mean())


def run_split(seed: int) -> dict:
    """Train all models on one random split and return their test results."""
    X, y = load_digits(return_X_y=True)
    train, test = stratified_split(y, test_size=0.5, seed=seed)
    tree = DecisionTree(seed=seed).fit(X[train], y[train])
    sk = RandomForestClassifier(N_TREES, criterion="entropy", random_state=seed)
    result = {
        "single": np.mean(tree.predict(X[test]) == y[test]),
        "reference": sk.fit(X[train], y[train]).score(X[test], y[test]),
    }
    for m in FEATURE_COUNTS:
        forest = RandomForest(N_TREES, max_features=m, seed=seed).fit(X[train], y[train])
        votes = forest.tree_predictions(X[test])
        result[m] = {
            "curve": [np.mean(majority_vote(votes[:b], 10) == y[test]) for b in TREE_COUNTS],
            "tree_accuracy": np.mean(votes == y[test]),
            "agreement": pairwise_agreement(votes),
        }
    return result


def main() -> None:
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(run_split, SEEDS))
    single = [r["single"] for r in runs]
    reference = [r["reference"] for r in runs]
    curves, tree_accuracy, agreement = (
        {m: [r[m][key] for r in runs] for m in FEATURE_COUNTS}
        for key in ("curve", "tree_accuracy", "agreement")
    )

    def stats(values) -> dict:
        return {"mean": round(float(np.mean(values)), 4), "std": round(float(np.std(values)), 4)}

    numbers = {
        "single_tree": stats(single),
        "scikit_learn_random_forest": stats(reference),
        "by_max_features": {
            m: {
                "forest_accuracy": stats(np.array(curves[m])[:, -1]),
                "accuracy_of_one_tree": stats(tree_accuracy[m]),
                "agreement_of_two_trees": stats(agreement[m]),
            }
            for m in FEATURE_COUNTS
        },
        "random_forest_beats_bagging_in_splits": int(
            np.sum(np.array(curves[8])[:, -1] > np.array(curves[64])[:, -1])
        ),
    }

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for m, color, label in [(8, BLUE, "Random forest"), (64, ORANGE, "Bagging")]:
        mean, std = 100 * np.mean(curves[m], axis=0), 100 * np.std(curves[m], axis=0)
        left.plot(TREE_COUNTS, mean, color=color, marker="o", label=label)
        left.fill_between(TREE_COUNTS, mean - std, mean + std, color=color, alpha=0.15, lw=0)
    left.axhline(100 * np.mean(single), color=MUTED, ls="--", lw=1.5, label="Single full tree")
    left.set_xscale("log")
    left.set_xticks(TREE_COUNTS, TREE_COUNTS)
    left.minorticks_off()
    left.set(title="More trees help, then level off", xlabel="Number of trees")
    left.set_ylabel("Test accuracy in %")
    left.legend(loc="lower right")

    for values, color, label in [
        ([np.array(curves[m])[:, -1] for m in FEATURE_COUNTS], BLUE, "Forest of 100 trees"),
        ([tree_accuracy[m] for m in FEATURE_COUNTS], ORANGE, "One tree of the forest"),
        ([agreement[m] for m in FEATURE_COUNTS], AQUA, "Agreement of two trees"),
    ]:
        right.plot(
            FEATURE_COUNTS, 100 * np.mean(values, axis=1), color=color, marker="o", label=label
        )
    right.set_xscale("log")
    right.set_xticks(FEATURE_COUNTS, FEATURE_COUNTS)
    right.minorticks_off()
    right.set(title="Weaker but more diverse trees", xlabel="Features tried per split")
    right.set_ylabel("%")
    right.set_ylim(0, 100)
    right.legend(loc="lower right")
    save("random_forest", fig, numbers)


if __name__ == "__main__":
    main()
