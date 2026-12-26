import numpy as np
import pytest
from sklearn.datasets import load_digits, make_moons
from sklearn.tree import DecisionTreeClassifier

from ml_from_scratch.forest import DecisionTree, RandomForest, best_split, entropy, majority_vote


def test_entropy_of_known_distributions():
    counts = np.array([[5, 5], [7, 0], [0, 0], [1, 3]])
    np.testing.assert_allclose(entropy(counts), [1, 0, 0, 0.811278], atol=1e-6)


def test_best_split_finds_separating_threshold():
    X = np.array([[4.0, 1.0], [9.0, 2.0], [5.0, 8.0], [8.0, 9.0]])
    y = np.array([0, 0, 1, 1])
    assert best_split(X, y, np.array([0, 1]), 2) == (1, 5.0, 1.0)
    assert best_split(np.ones((4, 2)), y, np.array([0, 1]), 2) is None


@pytest.mark.parametrize("depth", [1, 3, 5])
def test_tree_matches_scikit_learn(depth):
    X, y = make_moons(400, noise=0.3, random_state=1)
    ours = DecisionTree(max_depth=depth).fit(X, y).predict(X)
    # scikit-learn breaks ties between equally good splits at random, so try a few seeds.
    references = [
        DecisionTreeClassifier(criterion="entropy", max_depth=depth, random_state=seed)
        for seed in range(4)
    ]
    assert any(np.array_equal(ours, tree.fit(X, y).predict(X)) for tree in references)


def test_full_tree_fits_training_data_and_forest_beats_it():
    X, y = load_digits(return_X_y=True)
    tree = DecisionTree().fit(X[:900], y[:900])
    assert np.all(tree.predict(X[:900]) == y[:900])
    forest = RandomForest(n_trees=25).fit(X[:900], y[:900])
    tree_accuracy = np.mean(tree.predict(X[900:]) == y[900:])
    assert np.mean(forest.predict(X[900:]) == y[900:]) > tree_accuracy + 0.05


def test_forest_is_reproducible():
    X, y = make_moons(100, noise=0.3, random_state=0)
    a, b = (RandomForest(n_trees=5, seed=3).fit(X, y).tree_predictions(X) for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_majority_vote():
    np.testing.assert_array_equal(majority_vote(np.array([[0, 2], [1, 2], [1, 0]]), 3), [1, 2])
