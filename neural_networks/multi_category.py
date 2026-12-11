"""R-category discrete perceptron (one bipolar neuron per class).

Every neuron ``i`` computes ``o_i = sgn(w_i . y)``. After each pattern the
neurons that answered wrongly are corrected with

    w_i <- w_i + (c / 2) * (d_i - o_i) * y

Targets are bipolar: ``+1`` for the pattern's class, ``-1`` otherwise. The bias
is handled by an augmented input component of ``-1``.

Run ``python -m neural_networks.multi_category`` for the course example.
"""

from __future__ import annotations

from typing import List, Sequence


def sgn(value: float) -> int:
    return 1 if value > 0 else -1


class MultiCategoryPerceptron:
    def __init__(self, weights: Sequence[Sequence[float]], learning_rate: float = 1.0) -> None:
        self.weights: List[List[float]] = [list(w) for w in weights]
        self.learning_rate = learning_rate

    def predict(self, y: Sequence[float]) -> List[int]:
        return [sgn(sum(w * yi for w, yi in zip(neuron, y))) for neuron in self.weights]

    def train_step(self, y: Sequence[float], target: Sequence[int]) -> int:
        """Update the weights for one pattern. Returns how many neurons were wrong."""
        output = self.predict(y)
        wrong = 0
        for i, (d_i, o_i) in enumerate(zip(target, output)):
            if d_i != o_i:
                wrong += 1
                step = self.learning_rate / 2 * (d_i - o_i)
                self.weights[i] = [w + step * yi for w, yi in zip(self.weights[i], y)]
        return wrong

    def fit(self, inputs: Sequence[Sequence[float]], targets: Sequence[Sequence[int]], max_epochs: int = 100, verbose: bool = False) -> int:
        """Train until an epoch has no errors. Returns the number of epochs used."""
        if len(inputs) != len(targets):
            raise ValueError("inputs and targets must have the same length.")
        for epoch in range(1, max_epochs + 1):
            errors = sum(self.train_step(y, d) for y, d in zip(inputs, targets))
            if verbose:
                print(f"Epoch {epoch:3d} | wrong outputs = {errors} | W = {self.weights}")
            if errors == 0:
                return epoch
        return max_epochs


def main() -> None:
    # Augmented patterns (last component is the bias input -1).
    inputs = [[10, 2, -1], [2, -5, -1], [-5, 5, -1]]
    targets = [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
    initial_weights = [[1, -2, 0], [0, -1, 2], [1, 3, -1]]

    model = MultiCategoryPerceptron(initial_weights, learning_rate=1.0)
    epochs = model.fit(inputs, targets, verbose=True)

    print(f"\nConverged after {epochs} epoch(s).")
    for y, d in zip(inputs, targets):
        print(f"  pattern {y} -> {model.predict(y)} (target {d})")


if __name__ == "__main__":
    main()
