# Legacy code

`MultiLayer.py` is the first version of the multi-layer perceptron app. It is kept
unchanged for reference and is no longer maintained. It has known bugs: training from
its UI fails with a `TypeError` because the targets are never one-hot encoded.

Use the maintained version instead:

```bash
python -m neural_networks.gui
```
