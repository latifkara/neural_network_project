"""Multi-layer perceptron with ReLU hidden layers and a softmax output layer.

Training is online (one update per sample) with cross-entropy loss. With a
softmax output this makes the output-layer delta simply ``output - target``.
Two optimizers are supported:

* ``"gradient"``: plain gradient descent, ``w <- w - lr * grad``
* ``"momentum"``: ``v <- beta * v + lr * grad``, ``w <- w - v``
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence

from .preprocessing import StandardScaler, one_hot_encode

OPTIMIZERS = ("gradient", "momentum")


def relu(values: Sequence[float]) -> List[float]:
    return [v if v > 0 else 0.0 for v in values]


def relu_derivative(values: Sequence[float]) -> List[float]:
    return [1.0 if v > 0 else 0.0 for v in values]


def softmax(values: Sequence[float]) -> List[float]:
    # Subtracting the max keeps math.exp from overflowing.
    peak = max(values)
    exps = [math.exp(v - peak) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


class MultiLayerPerceptron:
    def __init__(
        self,
        n_inputs: int,
        hidden_sizes: Sequence[int],
        n_classes: int,
        learning_rate: float = 0.01,
        optimizer: str = "gradient",
        momentum: float = 0.9,
        seed: Optional[int] = None,
    ) -> None:
        optimizer = optimizer.lower()
        if optimizer not in OPTIMIZERS:
            raise ValueError(f"optimizer must be one of {OPTIMIZERS}, got {optimizer!r}.")
        if n_classes < 2:
            raise ValueError("At least two classes are required.")
        if any(size < 1 for size in hidden_sizes):
            raise ValueError("Every hidden layer needs at least one neuron.")

        self.layer_sizes = [n_inputs, *hidden_sizes, n_classes]
        self.n_classes = n_classes
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        self.momentum = momentum
        self.scaler = StandardScaler()
        self.loss_history: List[float] = []

        rng = random.Random(seed)
        # He-style uniform initialisation suits ReLU layers.
        self.weights: List[List[List[float]]] = []
        self.biases: List[List[float]] = []
        for fan_in, fan_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            limit = math.sqrt(6.0 / fan_in)
            self.weights.append([[rng.uniform(-limit, limit) for _ in range(fan_in)] for _ in range(fan_out)])
            self.biases.append([0.0] * fan_out)

        self.velocity_weights = [[[0.0] * len(row) for row in layer] for layer in self.weights]
        self.velocity_biases = [[0.0] * len(layer) for layer in self.biases]

    @property
    def n_layers(self) -> int:
        return len(self.weights)

    def _forward(self, x: Sequence[float]):
        """Return the pre-activations and activations of every layer."""
        activations = [list(x)]
        nets = []
        for index, (weights, biases) in enumerate(zip(self.weights, self.biases)):
            net = [sum(w * a for w, a in zip(row, activations[-1])) + b for row, b in zip(weights, biases)]
            nets.append(net)
            is_output = index == self.n_layers - 1
            activations.append(softmax(net) if is_output else relu(net))
        return nets, activations

    def _backward(self, nets, activations, target: Sequence[int]) -> None:
        deltas: List[List[float]] = [[] for _ in range(self.n_layers)]
        deltas[-1] = [o - t for o, t in zip(activations[-1], target)]
        for layer in range(self.n_layers - 2, -1, -1):
            next_weights = self.weights[layer + 1]
            next_delta = deltas[layer + 1]
            derivative = relu_derivative(nets[layer])
            deltas[layer] = [
                sum(next_weights[k][j] * next_delta[k] for k in range(len(next_delta))) * derivative[j]
                for j in range(len(nets[layer]))
            ]

        use_momentum = self.optimizer == "momentum"
        for layer in range(self.n_layers):
            inputs = activations[layer]
            for j, delta in enumerate(deltas[layer]):
                row = self.weights[layer][j]
                for k, a in enumerate(inputs):
                    step = self.learning_rate * delta * a
                    if use_momentum:
                        step = self.velocity_weights[layer][j][k] = self.momentum * self.velocity_weights[layer][j][k] + step
                    row[k] -= step
                step = self.learning_rate * delta
                if use_momentum:
                    step = self.velocity_biases[layer][j] = self.momentum * self.velocity_biases[layer][j] + step
                self.biases[layer][j] -= step

    def fit(self, inputs: Sequence[Sequence[float]], labels: Sequence[int], epochs: int, verbose: bool = False) -> List[float]:
        """Train on raw (unnormalised) inputs and integer labels ``0..n_classes-1``.

        Returns the mean cross-entropy loss of every epoch.
        """
        if not inputs:
            raise ValueError("Training data is empty.")
        if len(inputs) != len(labels):
            raise ValueError("inputs and labels must have the same length.")
        if any(len(x) != self.layer_sizes[0] for x in inputs):
            raise ValueError(f"Every sample must have {self.layer_sizes[0]} features.")

        samples = self.scaler.fit_transform(inputs)
        targets = one_hot_encode(labels, self.n_classes)

        for epoch in range(1, epochs + 1):
            total_loss = 0.0
            for x, t in zip(samples, targets):
                nets, activations = self._forward(x)
                total_loss += -sum(ti * math.log(max(o, 1e-12)) for ti, o in zip(t, activations[-1]))
                self._backward(nets, activations, t)
            mean_loss = total_loss / len(samples)
            self.loss_history.append(mean_loss)
            if verbose:
                print(f"Epoch {epoch:4d} | loss = {mean_loss:.6f}")
        return self.loss_history

    def predict_proba(self, x: Sequence[float]) -> List[float]:
        """Class probabilities for one raw input sample."""
        return self._forward(self.scaler.transform([x])[0])[1][-1]

    def predict(self, x: Sequence[float]) -> int:
        probabilities = self.predict_proba(x)
        return max(range(len(probabilities)), key=probabilities.__getitem__)

    def accuracy(self, inputs: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
        correct = sum(self.predict(x) == y for x, y in zip(inputs, labels))
        return correct / len(labels)
