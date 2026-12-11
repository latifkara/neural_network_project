"""Single-layer continuous perceptron trained with the delta rule.

Activation is the bipolar sigmoid ``f(net) = 2 / (1 + exp(-lambda * net)) - 1``
and the error is ``E = 1/2 * (d - o)^2``. Each sample updates the weights with

    w <- w + c * (d - o) * f'(net) * x,   f'(net) = lambda/2 * (1 - o^2)

Run ``python -m neural_networks.single_layer`` for the course example.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple


class ContinuousPerceptron:
    def __init__(self, weights: Sequence[float], learning_rate: float = 0.1, lambda_value: float = 1.0) -> None:
        self.weights: List[float] = list(weights)
        self.learning_rate = learning_rate
        self.lambda_value = lambda_value

    def bipolar_sigmoid(self, net: float) -> float:
        return 2.0 / (1.0 + math.exp(-self.lambda_value * net)) - 1.0

    def derivative(self, output: float) -> float:
        """Derivative of the bipolar sigmoid expressed through its output."""
        return self.lambda_value / 2.0 * (1.0 - output ** 2)

    def predict(self, x: Sequence[float]) -> float:
        if len(x) != len(self.weights):
            raise ValueError(f"Expected {len(self.weights)} inputs, got {len(x)}.")
        net = sum(w * xi for w, xi in zip(self.weights, x))
        return self.bipolar_sigmoid(net)

    def train_step(self, x: Sequence[float], target: float) -> Tuple[float, float]:
        """Apply one delta-rule update. Returns ``(error, output)`` before the update."""
        output = self.predict(x)
        error = 0.5 * (target - output) ** 2
        step = self.learning_rate * (target - output) * self.derivative(output)
        self.weights = [w + step * xi for w, xi in zip(self.weights, x)]
        return error, output

    def fit(self, inputs: Sequence[Sequence[float]], targets: Sequence[float], epochs: int, verbose: bool = False) -> List[float]:
        """Train for ``epochs`` passes. Returns the total error of every epoch."""
        if len(inputs) != len(targets):
            raise ValueError("inputs and targets must have the same length.")
        history = []
        for epoch in range(1, epochs + 1):
            total_error = sum(self.train_step(x, d)[0] for x, d in zip(inputs, targets))
            history.append(total_error)
            if verbose:
                weights = ", ".join(f"{w:.4f}" for w in self.weights)
                print(f"Epoch {epoch:3d} | error = {total_error:.6f} | w = [{weights}]")
        return history


def main() -> None:
    from .preprocessing import StandardScaler

    # Course example; the last column is the augmented bias input (-1).
    inputs = [[1, -2, 1, -1], [1.2, 1.5, -0.5, -1], [-1, 1, 0.5, -1]]
    targets = [-1, -1, 1]
    inputs = StandardScaler().fit_transform(inputs)

    model = ContinuousPerceptron([1, -1, 0, 0.5], learning_rate=0.1, lambda_value=1)
    model.fit(inputs, targets, epochs=20, verbose=True)

    print("\nPredictions:")
    for x, d in zip(inputs, targets):
        print(f"  target {d:+d} -> output {model.predict(x):+.3f}")


if __name__ == "__main__":
    main()
