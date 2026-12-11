"""From-scratch neural network models built for the Artificial Neural Systems course.

The models are written in plain Python (no NumPy) so every step of the
forward and backward passes stays visible.
"""

from importlib import import_module

# Exports are resolved lazily so ``python -m neural_networks.<module>`` does not
# import the module twice.
_EXPORTS = {
    "ContinuousPerceptron": "single_layer",
    "MultiCategoryPerceptron": "multi_category",
    "MultiLayerPerceptron": "mlp",
    "StandardScaler": "preprocessing",
    "one_hot_encode": "preprocessing",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
