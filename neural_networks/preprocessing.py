"""Data preprocessing helpers: z-score normalisation and one-hot encoding."""

from __future__ import annotations

from typing import List, Sequence

Matrix = List[List[float]]


class StandardScaler:
    """Z-score normalisation: ``x' = (x - mean) / std`` per feature.

    Constant columns (std == 0) are left unchanged. This keeps an augmented
    bias input such as a column of ``-1`` intact instead of turning it into
    zeros.
    """

    def __init__(self) -> None:
        self.means: List[float] = []
        self.stds: List[float] = []

    def fit(self, data: Sequence[Sequence[float]]) -> "StandardScaler":
        if not data:
            raise ValueError("Cannot fit a scaler on an empty dataset.")
        columns = list(zip(*data))
        self.means = [sum(col) / len(col) for col in columns]
        self.stds = [
            (sum((x - mean) ** 2 for x in col) / len(col)) ** 0.5
            for col, mean in zip(columns, self.means)
        ]
        return self

    def transform(self, data: Sequence[Sequence[float]]) -> Matrix:
        if not self.means:
            raise RuntimeError("StandardScaler.fit must be called before transform.")
        return [
            [x if std == 0 else (x - mean) / std for x, mean, std in zip(row, self.means, self.stds)]
            for row in data
        ]

    def fit_transform(self, data: Sequence[Sequence[float]]) -> Matrix:
        return self.fit(data).transform(data)


def one_hot_encode(labels: Sequence[int], n_classes: int | None = None) -> List[List[int]]:
    """Encode integer class labels ``0..n_classes-1`` as one-hot vectors."""
    if n_classes is None:
        n_classes = max(labels) + 1
    for label in labels:
        if not 0 <= label < n_classes:
            raise ValueError(f"Label {label} is outside the range 0..{n_classes - 1}.")
    return [[1 if i == label else 0 for i in range(n_classes)] for label in labels]
