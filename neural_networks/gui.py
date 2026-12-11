"""Interactive Tkinter app for the multi-layer perceptron.

Click on the canvas to add points for the selected class, choose the network
settings and press *Train*. The decision regions are painted on the canvas and
the loss curve is shown on the right.

Run with ``python -m neural_networks.gui``.
"""

from __future__ import annotations

import json
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from .mlp import MultiLayerPerceptron

CLASS_COLORS = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
REGION_COLORS = ["#f7c6c6", "#c6dcf2", "#c9ebc9", "#ffe0bf", "#e2d6ef", "#e3d4cf"]
CANVAS_SIZE = 600
AXIS_LIMIT = 10.0  # the canvas shows the square [-10, 10] x [-10, 10]
GRID_CELL = 10  # pixel size of one cell of the decision-region grid
POINT_RADIUS = 4
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def canvas_to_data(px: float, py: float) -> tuple[float, float]:
    scale = CANVAS_SIZE / (2 * AXIS_LIMIT)
    return round(px / scale - AXIS_LIMIT, 2), round(AXIS_LIMIT - py / scale, 2)


def data_to_canvas(x1: float, x2: float) -> tuple[float, float]:
    scale = CANVAS_SIZE / (2 * AXIS_LIMIT)
    return (x1 + AXIS_LIMIT) * scale, (AXIS_LIMIT - x2) * scale


class MultiLayerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Multi-Layer Perceptron")
        self.root.resizable(False, False)

        self.points: list[list[float]] = []
        self.labels: list[int] = []
        self.model: MultiLayerPerceptron | None = None

        self.n_classes = tk.IntVar(value=2)
        self.current_class = tk.StringVar(value="0")
        self.epochs = tk.StringVar(value="200")
        self.learning_rate = tk.StringVar(value="0.05")
        self.hidden_layers = tk.StringVar(value="8 8")
        self.optimizer = tk.StringVar(value="gradient")
        self.status = tk.StringVar(value="Click on the canvas to add points.")

        self._build_canvas()
        self._build_controls()
        self._draw_axes()

    # ----------------------------------------------------------------- layout
    def _build_canvas(self) -> None:
        self.canvas = tk.Canvas(self.root, width=CANVAS_SIZE, height=CANVAS_SIZE, bg="white", highlightthickness=1)
        self.canvas.grid(row=0, column=0, padx=10, pady=10)
        self.canvas.bind("<Button-1>", self.add_point)

    def _build_controls(self) -> None:
        panel = ttk.Frame(self.root, padding=10)
        panel.grid(row=0, column=1, sticky="ns")

        settings = ttk.LabelFrame(panel, text="Data", padding=8)
        settings.grid(row=0, column=0, sticky="ew")
        ttk.Label(settings, text="Number of classes").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(
            settings, from_=2, to=len(CLASS_COLORS), textvariable=self.n_classes,
            width=6, state="readonly", command=self._update_class_choices,
        ).grid(row=0, column=1, sticky="w", padx=5, pady=2)
        ttk.Label(settings, text="Class to draw").grid(row=1, column=0, sticky="w")
        self.class_box = ttk.Combobox(settings, textvariable=self.current_class, width=6, state="readonly")
        self.class_box.grid(row=1, column=1, sticky="w", padx=5, pady=2)
        self._update_class_choices()

        network = ttk.LabelFrame(panel, text="Network", padding=8)
        network.grid(row=1, column=0, sticky="ew", pady=8)
        rows = [
            ("Hidden layers (e.g. 8 8)", ttk.Entry(network, textvariable=self.hidden_layers, width=12)),
            ("Epochs", ttk.Entry(network, textvariable=self.epochs, width=12)),
            ("Learning rate", ttk.Entry(network, textvariable=self.learning_rate, width=12)),
            ("Optimizer", ttk.Combobox(network, textvariable=self.optimizer, values=["gradient", "momentum"], width=11, state="readonly")),
        ]
        for row, (text, widget) in enumerate(rows):
            ttk.Label(network, text=text).grid(row=row, column=0, sticky="w")
            widget.grid(row=row, column=1, sticky="w", padx=5, pady=2)

        buttons = ttk.Frame(panel)
        buttons.grid(row=2, column=0, sticky="ew")
        ttk.Button(buttons, text="Train", command=self.train).grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 4))
        ttk.Button(buttons, text="Clear", command=self.clear).grid(row=1, column=0, sticky="ew")
        ttk.Button(buttons, text="Save", command=self.save).grid(row=1, column=1, sticky="ew", padx=4)
        ttk.Button(buttons, text="Load", command=self.load).grid(row=1, column=2, sticky="ew")
        buttons.columnconfigure((0, 1, 2), weight=1)

        figure = Figure(figsize=(3.6, 2.6), dpi=100)
        self.loss_axes = figure.add_subplot()
        self.loss_canvas = FigureCanvasTkAgg(figure, master=panel)
        self.loss_canvas.get_tk_widget().grid(row=3, column=0, pady=8)
        self._plot_loss([])

        ttk.Label(panel, textvariable=self.status, wraplength=340, justify="left").grid(row=4, column=0, sticky="w")

    def _update_class_choices(self) -> None:
        choices = [str(i) for i in range(self.n_classes.get())]
        self.class_box["values"] = choices
        if self.current_class.get() not in choices:
            self.current_class.set(choices[-1])

    # ---------------------------------------------------------------- drawing
    def _draw_axes(self) -> None:
        middle = CANVAS_SIZE / 2
        self.canvas.create_line(0, middle, CANVAS_SIZE, middle, fill="#555", width=1, tags="axes")
        self.canvas.create_line(middle, 0, middle, CANVAS_SIZE, fill="#555", width=1, tags="axes")

    def _draw_point(self, x1: float, x2: float, label: int) -> None:
        px, py = data_to_canvas(x1, x2)
        r = POINT_RADIUS
        self.canvas.create_oval(px - r, py - r, px + r, py + r, fill=CLASS_COLORS[label], outline="black", tags="points")

    def _redraw(self) -> None:
        self.canvas.delete("all")
        if self.model is not None:
            self._draw_regions()
        self._draw_axes()
        for (x1, x2), label in zip(self.points, self.labels):
            self._draw_point(x1, x2, label)

    def _draw_regions(self) -> None:
        for py in range(0, CANVAS_SIZE, GRID_CELL):
            for px in range(0, CANVAS_SIZE, GRID_CELL):
                x1, x2 = canvas_to_data(px + GRID_CELL / 2, py + GRID_CELL / 2)
                color = REGION_COLORS[self.model.predict([x1, x2])]
                self.canvas.create_rectangle(px, py, px + GRID_CELL, py + GRID_CELL, fill=color, width=0, tags="regions")

    def _plot_loss(self, history: list[float]) -> None:
        ax = self.loss_axes
        ax.clear()
        ax.plot(range(1, len(history) + 1), history, color="#d62728", linewidth=1.5)
        ax.set_title("Training loss", fontsize=10)
        ax.set_xlabel("Epoch", fontsize=9)
        ax.set_ylabel("Cross-entropy", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.figure.tight_layout()
        self.loss_canvas.draw()

    # ---------------------------------------------------------------- actions
    def add_point(self, event: tk.Event) -> None:
        x1, x2 = canvas_to_data(event.x, event.y)
        label = int(self.current_class.get())
        self.points.append([x1, x2])
        self.labels.append(label)
        self._draw_point(x1, x2, label)
        self.status.set(f"{len(self.points)} point(s). Last: ({x1}, {x2}) -> class {label}")

    def _read_settings(self) -> tuple[list[int], int, float]:
        try:
            hidden = [int(n) for n in self.hidden_layers.get().split()]
            epochs = int(self.epochs.get())
            learning_rate = float(self.learning_rate.get())
        except ValueError:
            raise ValueError("Hidden layers must be integers separated by spaces; epochs an integer; learning rate a number.")
        if not hidden or min(hidden) < 1:
            raise ValueError("Enter at least one hidden layer with one or more neurons.")
        if epochs < 1 or learning_rate <= 0:
            raise ValueError("Epochs and learning rate must be positive.")
        return hidden, epochs, learning_rate

    def train(self) -> None:
        try:
            hidden, epochs, learning_rate = self._read_settings()
        except ValueError as error:
            messagebox.showerror("Invalid settings", str(error))
            return
        used_classes = set(self.labels)
        if len(used_classes) < 2:
            messagebox.showwarning("Not enough data", "Add points for at least two different classes.")
            return

        self.status.set("Training...")
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            n_classes = max(self.n_classes.get(), max(used_classes) + 1)
            self.model = MultiLayerPerceptron(2, hidden, n_classes, learning_rate=learning_rate, optimizer=self.optimizer.get())
            history = self.model.fit(self.points, self.labels, epochs)
        finally:
            self.root.config(cursor="")

        self._plot_loss(history)
        self._redraw()
        accuracy = self.model.accuracy(self.points, self.labels)
        self.status.set(f"Done. Final loss {history[-1]:.4f}, training accuracy {accuracy:.0%}.")

    def clear(self) -> None:
        self.points.clear()
        self.labels.clear()
        self.model = None
        self._plot_loss([])
        self._redraw()
        self.status.set("Cleared. Click on the canvas to add points.")

    def save(self) -> None:
        if not self.points:
            messagebox.showinfo("Nothing to save", "Add some points first.")
            return
        path = filedialog.asksaveasfilename(
            initialdir=EXAMPLES_DIR, defaultextension=".json", filetypes=[("JSON dataset", "*.json")]
        )
        if not path:
            return
        data = {
            "points": self.points,
            "labels": self.labels,
            "n_classes": self.n_classes.get(),
            "hidden_layers": self.hidden_layers.get(),
            "epochs": self.epochs.get(),
            "learning_rate": self.learning_rate.get(),
            "optimizer": self.optimizer.get(),
        }
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")
        self.status.set(f"Saved {len(self.points)} points to {Path(path).name}.")

    def load(self) -> None:
        path = filedialog.askopenfilename(initialdir=EXAMPLES_DIR, filetypes=[("JSON dataset", "*.json")])
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            points = [[float(x1), float(x2)] for x1, x2 in data["points"]]
            labels = [int(label) for label in data["labels"]]
            if len(points) != len(labels):
                raise ValueError("'points' and 'labels' have different lengths.")
            if labels and not 0 <= min(labels) <= max(labels) < len(CLASS_COLORS):
                raise ValueError(f"Labels must be between 0 and {len(CLASS_COLORS) - 1}.")
        except (OSError, ValueError, KeyError, TypeError) as error:
            messagebox.showerror("Could not load dataset", f"{Path(path).name}: {error}")
            return

        self.points, self.labels, self.model = points, labels, None
        n_classes = int(data.get("n_classes", max(labels, default=1) + 1))
        self.n_classes.set(max(2, min(n_classes, len(CLASS_COLORS))))
        self._update_class_choices()
        for key, var in [
            ("hidden_layers", self.hidden_layers),
            ("epochs", self.epochs),
            ("learning_rate", self.learning_rate),
            ("optimizer", self.optimizer),
        ]:
            if key in data:
                var.set(str(data[key]))
        self._plot_loss([])
        self._redraw()
        self.status.set(f"Loaded {len(points)} points from {Path(path).name}. Press Train.")


def main() -> None:
    root = tk.Tk()
    MultiLayerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
