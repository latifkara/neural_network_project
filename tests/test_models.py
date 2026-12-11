import math
import random

import pytest

from neural_networks import (
    ContinuousPerceptron,
    MultiCategoryPerceptron,
    MultiLayerPerceptron,
    StandardScaler,
    one_hot_encode,
)
from neural_networks.mlp import softmax


# --- preprocessing ---------------------------------------------------------

def test_scaler_gives_zero_mean_unit_std():
    data = [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]
    scaled = StandardScaler().fit_transform(data)
    for column in zip(*scaled):
        mean = sum(column) / len(column)
        std = (sum((x - mean) ** 2 for x in column) / len(column)) ** 0.5
        assert mean == pytest.approx(0.0)
        assert std == pytest.approx(1.0)


def test_scaler_keeps_constant_bias_column():
    scaled = StandardScaler().fit_transform([[1, -1], [2, -1], [3, -1]])
    assert [row[1] for row in scaled] == [-1, -1, -1]


def test_one_hot_encode():
    assert one_hot_encode([0, 2, 1]) == [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    with pytest.raises(ValueError):
        one_hot_encode([0, 3], n_classes=3)


# --- single layer ----------------------------------------------------------

def test_continuous_perceptron_matches_textbook_first_step():
    # Zurada, Introduction to Artificial Neural Systems, continuous perceptron example.
    model = ContinuousPerceptron([1, -1, 0, 0.5], learning_rate=0.1, lambda_value=1)
    model.train_step([1, -2, 0, -1], -1)
    assert model.weights == pytest.approx([0.974, -0.948, 0.0, 0.526], abs=1e-3)


def test_continuous_perceptron_error_decreases():
    inputs = [[1, -2, 0, -1], [0, 1.5, -0.5, -1], [-1, 1, 0.5, -1]]
    model = ContinuousPerceptron([1, -1, 0, 0.5], learning_rate=0.1)
    history = model.fit(inputs, [-1, -1, 1], epochs=100)
    assert history[-1] < history[0]


# --- multi category --------------------------------------------------------

def test_multi_category_perceptron_converges_on_course_example():
    inputs = [[10, 2, -1], [2, -5, -1], [-5, 5, -1]]
    targets = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    model = MultiCategoryPerceptron([[1, -2, 0], [0, -1, 2], [1, 3, -1]])
    epochs = model.fit(inputs, targets, max_epochs=50)
    assert epochs < 50
    assert [model.predict(y) for y in inputs] == targets


# --- multi layer -----------------------------------------------------------

def test_softmax_is_stable_for_large_inputs():
    probabilities = softmax([1000.0, 1000.0, -1000.0])
    assert sum(probabilities) == pytest.approx(1.0)
    assert probabilities[0] == pytest.approx(0.5)


def make_blobs(n_per_class=20, seed=0):
    rng = random.Random(seed)
    centers = [(-5, -5), (5, 5), (-5, 5)]
    inputs, labels = [], []
    for label, (cx, cy) in enumerate(centers):
        for _ in range(n_per_class):
            inputs.append([cx + rng.gauss(0, 1), cy + rng.gauss(0, 1)])
            labels.append(label)
    return inputs, labels


@pytest.mark.parametrize(
    "optimizer, learning_rate",
    [("gradient", 0.05), ("momentum", 0.005), ("Momentum", 0.005)],
)
@pytest.mark.parametrize("seed", range(3))
def test_mlp_learns_separable_blobs(optimizer, learning_rate, seed):
    inputs, labels = make_blobs()
    model = MultiLayerPerceptron(2, [8, 8], 3, learning_rate=learning_rate, optimizer=optimizer, seed=seed)
    history = model.fit(inputs, labels, epochs=60)
    assert history[-1] < history[0]
    assert model.accuracy(inputs, labels) == 1.0


def test_mlp_learns_xor():
    inputs = [[0, 0], [0, 1], [1, 0], [1, 1]] * 5
    labels = [0, 1, 1, 0] * 5
    model = MultiLayerPerceptron(2, [8], 2, learning_rate=0.1, seed=3)
    model.fit(inputs, labels, epochs=300)
    assert model.accuracy(inputs, labels) == 1.0


def test_mlp_probabilities_sum_to_one():
    inputs, labels = make_blobs(5)
    model = MultiLayerPerceptron(2, [4], 3, seed=0)
    model.fit(inputs, labels, epochs=1)
    assert sum(model.predict_proba([0.0, 0.0])) == pytest.approx(1.0)


def test_mlp_rejects_bad_configuration():
    with pytest.raises(ValueError):
        MultiLayerPerceptron(2, [4], 2, optimizer="adam")
    with pytest.raises(ValueError):
        MultiLayerPerceptron(2, [0], 2)
    with pytest.raises(ValueError):
        MultiLayerPerceptron(2, [4], 2).fit([], [], epochs=1)
