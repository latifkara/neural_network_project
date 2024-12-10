import random
import math
import tkinter as tk
from tkinter.ttk import *
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.backends.backend_tkagg as tkagg
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,  NavigationToolbar2Tk)
from matplotlib.figure import Figure
import re
import json


class Decision_boundary_draw:
    def __init__(self, input_data, output_data, model, canvas):
        self.input_data = input_data
        self.output_data = output_data
        self.model = model

        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.canvas_draw = FigureCanvasTkAgg(self.fig, master=canvas)
        self.canvas_draw.draw()
        self.canvas_draw.get_tk_widget().pack()

    def draw_boundary(self):

        x1 = [i[0] for i in self.input_data]
        x2 = [i[1] for i in self.input_data]

        x1_min, x1_max = min(x1) - 0.5, max(x1) + 0.5
        x2_min, x2_max = min(x2) - 0.5, max(x2) + 0.5

        x1_vals = np.linspace(x1_min, x1_max, 100)
        x2_vals = np.linspace(x2_min, x2_max, 100)
        xx1, xx2 = np.meshgrid(x1_vals, x2_vals)

        grid_points = np.c_[xx1.ravel(), xx2.ravel()]

        Z = [self.model.feed_forward(point) for point in grid_points]
        Z = np.array([np.argmax(output) for output in Z])
        Z = Z.reshape(xx1.shape)

        self.ax.contourf(xx1, xx2, Z, alpha=0.3, cmap='coolwarm')

        x_coords = [i[0] for i in self.input_data]
        y_coords = [i[1] for i in self.input_data]

        output_labels = [np.argmax(o) for o in self.output_data]

        self.ax.scatter(x_coords, y_coords, c=output_labels, cmap='coolwarm', edgecolors='k')
        self.ax.set_xlabel('X1')
        self.ax.set_ylabel('X2')
        self.ax.set_title('Decision Boundary for 2D Projection of Dataset')

        self.canvas_draw.draw()

class MultiLayer:
    def __init__(self, input_data, neurons_size, layer_size, output_data, learning_rate):
        self.layer_size = layer_size
        self.neurons_size = neurons_size
        self.input_data = self.normalize_data_zscore(input_data)
        self.output_data = self.one_hot_encode(output_data)
        print("input data: ", self.input_data)
        print("output data: ", self.output_data)
        self.learning_rate = learning_rate
        self.total_error = []

        # Initialize weights and biases
        self.weights = [
            self.generate_random(neurons_size[i - 1] if i > 0 else len(input_data[0]), neurons_size[i])
            for i in range(layer_size)
        ]
        self.biases = [self.generate_bias(neurons_size[i]) for i in range(layer_size)]

        # For momentum optimization
        self.velocity_weights = [
            [[0] * len(layer_weights) for layer_weights in layer] for layer in self.weights
        ]
        self.velocity_biases = [[0] * len(layer_biases) for layer_biases in self.biases]

    @staticmethod
    def generate_random(input_size, neuron_size):
        return [[random.random() * 0.9 for _ in range(input_size)] for _ in range(neuron_size)]

    @staticmethod
    def generate_bias(neuron_size):
        return [random.random() * 0.9 for _ in range(neuron_size)]

    @staticmethod
    def normalize_data_zscore(data):
        # Normalize each feature (x1, x2) separately
        transposed = list(zip(*data))  # Get x1, x2 as separate lists
        normalized = []

        for feature in transposed:
            mean_val = sum(feature) / len(feature)  # Mean
            std_val = (sum((x - mean_val) ** 2 for x in feature) / len(feature)) ** 0.5  # Standard deviation
            # Z-Score normalization
            normalized_feature = [round((val - mean_val) / std_val, 3) for val in feature]
            normalized.append(normalized_feature)

        # Transpose to return back to original form
        return list(zip(*normalized))

    @staticmethod
    def relu(net_list):
        return [max(0, net) for net in net_list]

    @staticmethod
    def derive_relu(net_list):
        return [1 if net > 0 else 0 for net in net_list]

    @staticmethod
    def softmax_function(net_output):
        try:
            exp_values = [math.exp(net) for net in net_output]
        except:
            raise Exception("you can't calculate the number with math.exp")

        total = sum(exp_values)
        if total != 0:
            return [value / total for value in exp_values]
        else:
            return 0

    @staticmethod
    def one_hot_encode(output_data):
        num_classes = len(set(output_data))
        return [[1 if i == target else 0 for i in range(num_classes)] for target in output_data]

    def feed_forward(self, sample_input):
        self.layer_outputs = []
        self.layer_nets = []
        current_input = sample_input

        for layer in range(self.layer_size):
            net = [
                sum(w * inp for w, inp in zip(weights, current_input)) + bias
                for weights, bias in zip(self.weights[layer], self.biases[layer])
            ]
            self.layer_nets.append(net)
            output = self.relu(net) if layer < self.layer_size - 1 else self.softmax_function(net)
            self.layer_outputs.append(output)
            current_input = output

        return self.layer_outputs[-1]

    def momentum_optimizer(self, sample_input, target_output):
        deltas = [0] * self.layer_size

        # Output layer delta (Softmax with MSE)
        deltas[-1] = [(pred - target) for pred, target in zip(self.layer_outputs[-1], target_output)]

        # Hidden layer deltas
        for layer in range(self.layer_size - 2, -1, -1):
            deltas[layer] = [
                sum(
                    self.weights[layer + 1][k][j] * deltas[layer + 1][k]
                    for k in range(self.neurons_size[layer + 1])
                ) * self.derive_relu(self.layer_nets[layer])[j]
                for j in range(self.neurons_size[layer])
            ]

        # Update weights and biases with momentum optimization
        for layer in range(self.layer_size):
            for j in range(len(self.weights[layer])):
                for k in range(len(self.weights[layer][j])):
                    input_value = (
                        sample_input[k] if layer == 0
                        else self.layer_outputs[layer - 1][k]
                    )

                    # Momentum optimization for weights
                    self.velocity_weights[layer][j][k] = (
                            0.9 * self.velocity_weights[layer][j][k] +
                            self.learning_rate * deltas[layer][j] * input_value
                    )
                    self.weights[layer][j][k] -= self.velocity_weights[layer][j][k]

                # Momentum optimization for biases
                self.velocity_biases[layer][j] = (
                        0.9 * self.velocity_biases[layer][j] +
                        self.learning_rate * deltas[layer][j]
                )
                self.biases[layer][j] -= self.velocity_biases[layer][j]

    def gradient_optimizer(self, sample_input, target_output):
        deltas = [0] * self.layer_size

        errors = [target_val - output_val for target_val, output_val in zip(target_output, self.layer_outputs[-1])]

        deltas[-1] = [
            error * output * (1 - output)
            for error, output in zip(errors, self.layer_outputs[-1])
        ]
        for layer in range(self.layer_size - 2, -1, -1):
            deltas[layer] = [
                sum(self.weights[layer + 1][k][j] * deltas[layer + 1][k] for k in range(self.neurons_size[layer + 1]))
                * (1 if self.layer_nets[layer][j] > 0 else 0)  # ReLU'nun türevi
                for j in range(self.neurons_size[layer])
            ]

        # Update weights and biases
        for layer in range(self.layer_size):
            for j in range(len(self.weights[layer])):
                for k in range(len(self.weights[layer][j])):
                    input_value = (
                        sample_input[k] if layer == 0
                        else self.layer_outputs[layer - 1][k]
                    )
                    self.weights[layer][j][k] -= self.learning_rate * deltas[layer][j] * input_value
                self.biases[layer][j] -= self.learning_rate * deltas[layer][j]

    def backward(self, sample_input, output, optimizer='gradient'):
        if optimizer == 'gradient':
            self.gradient_optimizer(sample_input, output)
        else:
            self.momentum_optimizer(sample_input, output)

    def train(self, epochs, optimizer):
        for epoch in range(epochs):
            total_loss = 0
            for sample_input, target_output in zip(self.input_data, self.output_data):
                predicted_output = self.feed_forward(sample_input)
                loss = sum((target - output) ** 2 for target, output in zip(target_output, predicted_output)) / len(
                    target_output)
                total_loss += loss
            self.total_error.append(total_loss)

            # Backpropagation step
            for sample_input, target_output in zip(self.input_data, self.output_data):
                self.backward(sample_input, target_output, optimizer)

            print(f"Epoch {epoch + 1}, Loss: {total_loss / len(self.input_data)}")

        return self.input_data, self.output_data, self.total_error


class MultiLayerApp:
    def __init__(self, root):
        self.window = root
        self.window.title("Multi Layer")

        # Canvas size
        self.canvas_width = 600
        self.canvas_height = 600
        self.canvas = tk.Canvas(self.window, width=self.canvas_width, height=self.canvas_height, bg="white")
        self.canvas.grid(row=0, column=0)

        # Draw axis lines
        center_x = self.canvas_width // 2
        center_y = self.canvas_height // 2
        self.canvas.create_line(0, center_y, self.canvas_width, center_y, fill="black", width=2)
        self.canvas.create_line(center_x, 0, center_x, self.canvas_height, fill="black", width=2)

        # Frame for entries and buttons
        self.frame = tk.Frame(self.window, bg='lightblue')
        self.frame.grid(row=0, column=1, padx=10, pady=10, sticky="ns")
        self.inputs = []
        self.neuron_size = []
        self.target_list = []

        self.setup_ui()

    def setup_ui(self):
        # Frame for entries and labels
        frame_entry_combo = tk.Frame(self.frame, bg='lightblue')
        frame_entry_combo.grid(row=1, column=0, columnspan=2, pady=5)

        label1 = tk.Label(self.frame, text="Class Size", bg='lightblue')
        label1.grid(row=0, column=0, padx=5, pady=5, sticky="e")

        self.str_value = tk.StringVar()
        self.str_value.trace("w", self.process_entry)
        self.entry1 = tk.Entry(self.frame, textvariable=self.str_value)
        self.entry1.grid(row=0, column=1, padx=5, pady=5, sticky="w")

        label2 = tk.Label(self.frame, text="Class Size", bg='lightblue')
        label2.grid(row=0, column=2, padx=5, pady=5, sticky="e")

        # Epoch and Optimizer Class
        label2 = tk.Label(self.frame, text="Epoch", bg='lightblue')
        label2.grid(row=1, column=0, padx=5, pady=5, sticky="e")

        self.entry2 = tk.Entry(self.frame)
        self.entry2.grid(row=1, column=1, padx=5, pady=5, sticky="w")

        label4 = tk.Label(self.frame, text="Optimizer Class", bg='lightblue')
        label4.grid(row=1, column=2, padx=5, pady=5, sticky="e")

        self.combo_list = list(range(2))
        self.combobox = Combobox(self.frame, values=self.combo_list, state='readonly')
        self.combobox.bind('<<ComboboxSelected>>', self.draw_points)
        self.combobox.grid(row=0, column=3, padx=5, pady=5)

        self.combobox_optimizer = Combobox(self.frame, values=["Gradient", "Momentum"], state="readonly")
        self.combobox_optimizer.grid(row=1, column=3, padx=5, pady=5, sticky="w")

        # Hidden Layer Size
        label5 = tk.Label(self.frame, text="Hidden Layer Size", bg='lightblue')
        label5.grid(row=2, column=0, columnspan=2, padx=5, pady=5)

        self.entry3 = tk.Entry(self.frame, width=40)
        self.entry3.grid(row=2, column=2, columnspan=2, padx=5, pady=5)

        # Buttons
        button1 = tk.Button(self.frame, text="Select Values", command=self.get_values)
        button1.grid(row=3, column=0, columnspan=4, pady=5)

        button2 = tk.Button(self.frame, text="Training", command=self.start_training)
        button2.grid(row=4, column=0, columnspan=4, pady=5)

        button3 = tk.Button(self.frame, text="Clean", command=self.re_start_frame)
        button3.grid(row=5, column=1, padx=2, pady=5)

        button4 = tk.Button(self.frame, text="Save", command=self.save_input)
        button4.grid(row=5, column=2, padx=2, pady=5)

        button5 = tk.Button(self.frame, text="Load", command=self.load_input)
        button5.grid(row=5, column=3, padx=2, pady=5)

    def load_input(self):

        self.inputs = []
        self.target_list = []
        with open('inputs/input_data.txt', 'r') as f:
            data = json.load(f)
            print(data)

        sample_input = data["inputs"]
        print(type(sample_input))
        regex_input = "(-?[0-9]+.[0-9]+, -?[0-9]+.[0-9]+)"
        for sample in sample_input:
            matches = re.finditer(regex_input, sample, re.MULTILINE)
            for matchNum, match in enumerate(matches, start=1):
                for groupNum in range(0, len(match.groups())):
                    groupNum = groupNum + 1
                    sample_input = match.group(groupNum).split(",")
                    sample_input = list(map(float, sample_input))
                    self.inputs.append(sample_input)

        target_output = data["outputs"]
        regex_output = r"(\d+, \d+)"
        for output in target_output:
            match_outputs = re.finditer(regex_output, output)
            for matchNum, match in enumerate(match_outputs, start=1):
                for groupNum in range(0, len(match.groups())):
                    groupNum = groupNum + 1
                    target_output = match.group(groupNum).split(",")
                    target_output = list(map(int, target_output))
                    self.target_list.append(target_output)

        self.epochs = int(data["epochs"])

        neuron_regex = "(\d+, \d)"
        neurons = data["neuron_size"]
        for neuron in neurons:
            self.neuron_size.append(neuron)

        self.layer_size = int(data["layer_size"])

        print("input values: ", self.inputs)
        print("output values: ", self.target_list)
        print("epochs: ", self.epochs)
        print("neuron size: ", self.neuron_size)
        print("layer size: ", self.layer_size)


    def save_input(self):
        data = {"inputs": self.get_input(),
                "outputs": self.get_output(),
                "epochs": self.epochs,
                "neuron_size": self.neuron_size,
                "layer_size": self.layer_size}

        with open('inputs/input_data.txt', 'w') as f:
            f.writelines(json.dumps(data))
            print("saved data correctly")

    def set_input(self, sample_input):
        self.input_data = list(map(str, sample_input))

    def set_output(self, target_output):
        self.output_data = list(map(str, target_output))

    def get_input(self):
        return self.input_data

    def get_output(self):
        return self.output_data

    def re_start_frame(self):
        self.window.destroy()
        root = tk.Tk()
        app = MultiLayerApp(root)
        root.mainloop()


    def get_values(self):
        self.epochs = int(self.entry2.get())
        self.neuron_size = list(map(int, self.entry3.get().split()))
        self.layer_size = len(self.neuron_size)
        self.optimizer_selected = self.combobox_optimizer.get()
        print("optimizer: ", self.optimizer_selected)

    def process_entry(self, *args):
        number = int(self.str_value.get())
        print("number: ", number)
        self.combo_list = list(range(number))
        self.combobox["values"] = self.combo_list

    def canvas_draw(self, event):
        x, y = event.x, event.y
        x1 = int((x / 30) - 10)
        x2 = int(10 - (y / 30))
        X = [x1, x2]
        print("x1: ", x1, "x2: ", x2)
        self.inputs.append(X)
        target = int(self.combobox.get())
        self.target_list.append(target)

        self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=['black', 'red', 'blue', 'yellow'][target - 1])

    def draw_points(self, events):
        self.canvas.bind("<Button-1>", lambda events: self.canvas_draw(events))

    def plot_error(self, total_error):
        # Embed the figure into tkinter's frame
        fig, ax = plt.subplots(figsize=(5, 3))  # Optimize figure size for better visibility
        self.canvas_draw = FigureCanvasTkAgg(fig, master=self.frame)

        # Align the plot below button2
        self.canvas_draw.get_tk_widget().grid(row=7, column=0, columnspan=4)  # Adjust grid position

        # Plot the error data
        ax.plot(total_error, label="Error", color="red", linewidth=2)
        ax.set_title("Training Error", fontsize=12)
        ax.set_xlabel("Epochs", fontsize=10)
        ax.set_ylabel("Error", fontsize=10)
        ax.legend(loc="upper right")
        ax.grid(True, linestyle="--", alpha=0.7)
        self.canvas_draw.draw()

    def start_training(self):
        multi_layer = MultiLayer(self.inputs, self.neuron_size, self.layer_size, self.target_list, learning_rate=0.01)
        sample_input, target_output, total_error = multi_layer.train(epochs=self.epochs, optimizer=self.optimizer_selected)
        self.set_input(sample_input)
        self.set_output(target_output)
        self.plot_error(total_error)
        decision_boundary = Decision_boundary_draw(sample_input, target_output, multi_layer, self.canvas)
        decision_boundary.draw_boundary()


if __name__ == "__main__":
    root = tk.Tk()
    app = MultiLayerApp(root)
    root.mainloop()

