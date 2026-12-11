# Neural Networks from Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/latifkara/neural_network_project/blob/main/notebooks/mlp_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Course project for **Artificial Neural Systems** (KTU, M.Sc., Fall 2024). It contains
three classic neural network models written in plain Python, with no ML framework, so
every forward and backward step is visible:

| Model | Module | What it does |
|---|---|---|
| Continuous perceptron | [`neural_networks/single_layer.py`](neural_networks/single_layer.py) | Single neuron with a bipolar sigmoid, trained with the delta rule |
| Multi-category perceptron | [`neural_networks/multi_category.py`](neural_networks/multi_category.py) | One discrete (sign) neuron per class, trained with the R-category perceptron rule |
| Multi-layer perceptron | [`neural_networks/mlp.py`](neural_networks/mlp.py) | ReLU hidden layers, softmax output, cross-entropy loss, gradient descent or momentum |

There is also an **interactive desktop app** ([`neural_networks/gui.py`](neural_networks/gui.py)).
You click points onto a plane, choose the network shape and optimizer, and watch the
loss curve and the learned decision regions.

## Installation

Requires Python 3.9+ with Tkinter (bundled with the standard Python installers on Windows and macOS;
on Debian/Ubuntu run `sudo apt install python3-tk`).

```bash
git clone https://github.com/latifkara/neural_network_project.git
cd neural_network_project
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Interactive MLP app

```bash
python -m neural_networks.gui
```

1. Set the **number of classes** and choose the **class to draw**, then click on the canvas to add points.
2. Set the hidden layers (for example `8 8` gives two hidden layers of 8 neurons), epochs, learning rate and optimizer.
   The output layer gets one neuron per class automatically.
3. Press **Train**. The canvas is coloured by the predicted class and the loss curve appears on the right.
4. Use **Save** and **Load** to keep datasets as JSON. Two ready-made datasets are in [`examples/`](examples/):
   `three_clusters.json` and `xor_quadrants.json` (not linearly separable).

### Using the models in code

```python
from neural_networks import MultiLayerPerceptron

X = [[-5, -4], [-4, -5], [5, 4], [4, 5]]
y = [0, 0, 1, 1]

model = MultiLayerPerceptron(n_inputs=2, hidden_sizes=[8], n_classes=2,
                             learning_rate=0.01, optimizer="momentum", seed=0)
model.fit(X, y, epochs=100)        # inputs are z-score normalised internally
print(model.predict([3, 3]))       # -> 1
print(model.predict_proba([3, 3])) # class probabilities
```

### Course exercises

```bash
python -m neural_networks.single_layer     # continuous perceptron, delta rule
python -m neural_networks.multi_category   # 3-class discrete perceptron
```

### Notebook

[`notebooks/mlp_demo.ipynb`](notebooks/mlp_demo.ipynb) trains the MLP with both optimizers and plots the
loss curves and decision regions. Open it with the Colab badge above, or locally with Jupyter.

[`notebooks/artificial_neural_systems_notes.ipynb`](notebooks/artificial_neural_systems_notes.ipynb) holds the
original course working notes: the perceptron and delta learning rules, the multi-category single-layer
network and early multi-layer experiments that led to this package. It is kept as written, for reference.

## How the MLP works

- **Normalisation:** each input feature is z-score normalised, `x' = (x - mean) / std`. Constant columns are left unchanged.
- **Forward pass:** `net = W·a + b`, with ReLU in hidden layers and softmax at the output.
- **Loss:** cross-entropy. With a softmax output, the output-layer error is simply `output - target`.
- **Backward pass:** the errors are propagated back through the ReLU derivatives, and the weights are updated after every sample:
  - gradient descent: `w <- w - lr * grad`
  - momentum: `v <- 0.9 * v + lr * grad`, `w <- w - v`

  Momentum takes steps about 10× larger than gradient descent at the same learning rate
  (`1 / (1 - 0.9)`), so use a learning rate about 10× smaller (e.g. `0.005` instead of `0.05`).

The full derivations are in the reports in [`docs/`](docs/) (in Turkish).

## Project structure

```
neural_networks/   models (preprocessing, single_layer, multi_category, mlp) and the Tkinter app (gui)
tests/             pytest suite
notebooks/         Colab / Jupyter demo and the original course notes
examples/          sample datasets for the app
docs/              project reports (single-layer and multi-layer)
legacy/            the first version of the MLP app, kept for reference
```

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

## License

Released under the [MIT License](LICENSE).
