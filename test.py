import tkinter as tk
import numpy as np


# Sigmoid activation function and its derivative
def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def sigmoid_derivative(x):
    return x * (1 - x)


# Define a neural network model (with 3 inputs, 6 neurons in the hidden layer, 3 output neurons)
class SimpleNN:
    def __init__(self):
        self.input_size = 3
        self.hidden_size = 6
        self.output_size = 3

        # Random initialization of weights and biases
        self.weights1 = np.random.randn(self.input_size, self.hidden_size)  # Weights between input and hidden layer
        self.bias1 = np.zeros((1, self.hidden_size))  # Bias for the hidden layer
        self.weights2 = np.random.randn(self.hidden_size, self.output_size)  # Weights between hidden and output layer
        self.bias2 = np.zeros((1, self.output_size))  # Bias for the output layer

    def forward(self, X):
        # Forward pass through the network

        self.hidden_layer_input = np.dot(X, self.weights1) + self.bias1
        self.hidden_layer_output = sigmoid(self.hidden_layer_input)
        self.output_layer_input = np.dot(self.hidden_layer_output, self.weights2) + self.bias2
        self.output_layer_output = sigmoid(self.output_layer_input)
        return self.output_layer_output

    def backpropagate(self, X, y, learning_rate):
        # Backpropagation to update weights and biases
        output_error = y - self.output_layer_output
        output_delta = output_error * sigmoid_derivative(self.output_layer_output)

        hidden_error = output_delta.dot(self.weights2.T)
        hidden_delta = hidden_error * sigmoid_derivative(self.hidden_layer_output)

        # Update weights and biases
        self.weights2 += self.hidden_layer_output.T.dot(output_delta) * learning_rate
        self.bias2 += np.sum(output_delta, axis=0, keepdims=True) * learning_rate
        self.weights1 += X.T.dot(hidden_delta) * learning_rate
        self.bias1 += np.sum(hidden_delta, axis=0, keepdims=True) * learning_rate


# Function to generate synthetic 3D data for training
def generate_data():
    np.random.seed(42)
    X = np.random.uniform(-3, 3, (300, 3))  # 3D input features
    y = np.argmax(np.sum(X, axis=1) > 0, axis=0)  # 2 classes: 0 or 1 based on sum of inputs
    return X, y


# Function to draw decision boundary
def draw_decision_boundary(canvas, nn, X, epoch, width=600, height=600):
    # Define the limits of the input space
    # Create a range of values for the grid
    x_vals = [-3 + (6 / 29) * i for i in range(30)]  # Dividing range into 30 points
    y_vals = [-3 + (6 / 29) * i for i in range(30)]  # Dividing range into 30 points

    # Create the mesh grid manually
    X1, X2 = [], []
    for x in x_vals:
        for y in y_vals:
            X1.append(x)
            X2.append(y)

    # Create grid points (Z axis is set to 0 for 2D visualization)
    grid_points = [[x, y, 0] for x, y in zip(X1, X2)]
    print("grid points: ", grid_points)
    # Perform forward pass for all grid points
    print("draw a points")
    predictions = [nn.forward([point])[0] for point in grid_points]
    print("predictions: ", predictions)
    # Determine predicted classes (using argmax equivalent)
    predicted_classes = [max(range(len(p)), key=lambda i: p[i]) for p in predictions]
    print("prediction classes: ", predicted_classes)

    # Clear the canvas and draw the decision boundary
    canvas.delete("all")  # Clear previous drawings

    # Draw the decision boundary
    for i in range(len(predicted_classes)):
        x = int((X1[i] + 3) * width / 6)  # Scale x to fit in canvas
        y = int((X2[i] + 3) * height / 6)  # Scale y to fit in canvas
        color = "red" if predicted_classes[i] == 0 else ("green" if predicted_classes[i] == 1 else "blue")
        canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline=color)

    # Display the current epoch
    canvas.create_text(width - 50, 20, text=f"Epoch: {epoch}", fill="black")


# Function to train the neural network with visualization in each epoch
def train_and_visualize(canvas, nn, X, y, epochs, learning_rate, width, height):
    for epoch in range(epochs):
        nn.forward(X)
        nn.backpropagate(X, y, learning_rate)
        if epoch % 10 == 0:  # Update visualization every 10 epochs
            draw_decision_boundary(canvas, nn, X, epoch, width, height)


# Create the Tkinter window
root = tk.Tk()
root.title('Training and Visualization of Decision Boundary')

# Set canvas dimensions
width = 600
height = 600
canvas = tk.Canvas(root, width=width, height=height)
canvas.pack()

# Generate synthetic data and initialize neural network
X, y = generate_data()
y_one_hot = np.eye(3)[y]  # One-hot encode the labels
nn = SimpleNN()

# Add a button to start training
button = tk.Button(root, text="Start Training",
                   command=lambda: train_and_visualize(canvas, nn, X, y_one_hot, epochs=100, learning_rate=0.01,
                                                       width=width, height=height))
button.pack()

# Run the Tkinter main loop
root.mainloop()















import tkinter as tk
import random
import math


# ReLU activation function
def relu(x):
    return max(0, x)


# Softmax function
def softmax(x):
    exp_x = [math.exp(i) for i in x]
    total = sum(exp_x)
    return [i / total for i in exp_x]


# Define the Neural Network
class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Initialize weights and biases randomly
        self.weights1 = [[random.uniform(-1, 1) for _ in range(hidden_size)] for _ in range(input_size)]
        self.bias1 = [random.uniform(-1, 1) for _ in range(hidden_size)]
        self.weights2 = [[random.uniform(-1, 1) for _ in range(output_size)] for _ in range(hidden_size)]
        self.bias2 = [random.uniform(-1, 1) for _ in range(output_size)]

    def forward(self, X):
        # Hidden layer computations
        hidden_layer_input = [sum(X[j] * self.weights1[j][i] for j in range(self.input_size)) + self.bias1[i] for i in range(self.hidden_size)]
        hidden_layer_output = [relu(i) for i in hidden_layer_input]

        # Output layer computations
        output_layer_input = [sum(hidden_layer_output[j] * self.weights2[j][i] for j in range(self.hidden_size)) + self.bias2[i] for i in range(self.output_size)]
        output_layer_output = softmax(output_layer_input)
        return output_layer_output


# Generate synthetic data
def generate_data():
    class1 = [[random.uniform(-2, 0) for _ in range(6)] for _ in range(50)]  # Class 0
    class2 = [[random.uniform(0, 2) for _ in range(6)] for _ in range(50)]  # Class 1
    labels = [0] * 50 + [1] * 50
    return class1 + class2, labels


# Map input coordinates to canvas coordinates
def map_to_canvas(x, y, width, height):
    canvas_x = int((x + 2) / 4 * width)
    canvas_y = int((y + 2) / 4 * height)
    return canvas_x, canvas_y


# Draw decision boundary line
def draw_decision_boundary_line(canvas, nn, width, height, resolution=100):
    canvas.delete("all")  # Clear canvas

    # Collect points on the decision boundary
    boundary_points = []

    for i in range(resolution):
        x1 = -2 + i * (4 / resolution)
        for j in range(resolution):
            x2 = -2 + j * (4 / resolution)
            input_data = [x1, x2] + [0] * 4  # Fix other inputs to 0

            # Predict class for this point
            output = nn.forward(input_data)
            predicted_class = output.index(max(output))

            # Compare with the neighboring point
            neighbor_data = [x1 + (4 / resolution), x2] + [0] * 4
            neighbor_output = nn.forward(neighbor_data)
            neighbor_class = neighbor_output.index(max(neighbor_output))

            if predicted_class != neighbor_class:  # Class change indicates boundary
                boundary_points.append((x1, x2))

    # Draw the boundary points as a line
    for point in boundary_points:
        x, y = map_to_canvas(point[0], point[1], width, height)
        canvas.create_oval(x - 1, y - 1, x + 1, y + 1, fill="black", outline="black")


# Draw data points
def draw_data_points(canvas, data, labels, width, height):
    for point, label in zip(data, labels):
        canvas_x, canvas_y = map_to_canvas(point[0], point[1], width, height)
        color = "red" if label == 0 else "blue"
        canvas.create_oval(canvas_x - 3, canvas_y - 3, canvas_x + 3, canvas_y + 3, fill=color, outline=color)


# Main application
def main():
    # Initialize Tkinter window
    root = tk.Tk()
    root.title("Decision Boundary Line Visualization")

    # Canvas dimensions
    width = 600
    height = 600

    # Create canvas
    canvas = tk.Canvas(root, width=width, height=height, bg="white")
    canvas.pack()

    # Generate data
    data, labels = generate_data()

    # Initialize Neural Network
    nn = NeuralNetwork(input_size=6, hidden_size=12, output_size=2)

    # Button to draw decision boundary line
    def train_and_draw():
        draw_data_points(canvas, data, labels, width, height)
        draw_decision_boundary_line(canvas, nn, width, height)

    button = tk.Button(root, text="Visualize Decision Boundary", command=train_and_draw)
    button.pack()

    # Run Tkinter main loop
    root.mainloop()


if __name__ == "__main__":
    main()









import tkinter as tk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.datasets import make_blobs
from sklearn.neural_network import MLPClassifier
import numpy as np

# Step 1: Generate Data
X, y = make_blobs(n_samples=300, centers=6, cluster_std=1.2, random_state=42)

# Step 2: Train a Neural Network
model = MLPClassifier(hidden_layer_sizes=(10, 10), max_iter=500, random_state=42)
model.fit(X, y)

# Step 3: Create the Plot with Decision Boundary
def create_decision_boundary_plot():
    fig = Figure(figsize=(6, 6))
    ax = fig.add_subplot(111)

    # Create a mesh grid
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 500), np.linspace(y_min, y_max, 500))

    print("xx shape", xx.shape)
    # Predict on the grid
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    predictions = model.predict(grid_points)
    predictions = predictions.reshape(xx.shape)
    print("predictions: ", predictions)
    print("xx: ", xx)
    print("yy: ", yy)

    # Plot decision boundary
    ax.contourf(xx, yy, predictions, alpha=0.6, cmap='Paired')
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k', cmap='Paired')

    ax.set_title("Decision Boundaries")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    return fig

# Step 4: Embed the Plot in Tkinter
def display_plot_in_tkinter():
    root = tk.Tk()
    root.title("Matplotlib Plot in Tkinter")

    # Create the Matplotlib figure
    fig = create_decision_boundary_plot()

    # Embed the figure in the Tkinter window
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=1)

    # Add a Quit button
    quit_button = tk.Button(root, text="Quit", command=root.quit)
    quit_button.pack(side=tk.BOTTOM)

    # Run the Tkinter main loop
    root.mainloop()

# Step 5: Display the plot
display_plot_in_tkinter()



import math

def sigmoid_function(lambda_value, net):
    exp = - lambda_value * net
    return (2 / (1 + math.exp(exp))) - 1

def transpose(x_values):
    x_list = []
    x_list_samples = []
    for i in range(len(x_values[0])):
        x_list = []
        for j in range(len(x_values)):
            x_list.append(x_values[j][i])
        x_list_samples.append(x_list)
    return x_list_samples

def mean_val(value):
    return round(sum(value) / len(value), 2)

def varyans_val(sum_square, value_size):
    return round(sum_square / value_size, 2)

def standart_divation(varyans):
    return varyans ** 1/2

def sum_square_divation(x_samples, row, mean):
    sum_square_div = 0
    for column in range(len(x_samples[row])):
            sum_square_div += (x_samples[row][column] - mean) ** 2
    return sum_square_div

def sum_square_divation(x_samples, row, mean):
    sum_square_div = 0
    for column in range(len(x_samples[row])):
            sum_square_div += (x_samples[row][column] - mean) ** 2
    return sum_square_div

def varyans_val(sum_square, value_size):
    return round(sum_square / value_size, 2)

def standart_divation(varyans):
    return varyans ** 1/2

def f_net_function(lambda_value, net):
    return round(1/2 * (1 - sigmoid_function(lambda_value, net) ** 2), 3)

def forward(intial_weight, x_samples, d_samples, n, m, step):
    net = 0
    for i in range(n):
        #print("X samples:", x_samples[step][i])
        net += round(intial_weight[i] * x_samples[step][i+1], 3)
    print("net:",net)
    net += round(intial_weight[n], 3)
    f_net = f_net_function(lambda_val, net)
    error = 1/2 * (d_samples[step] - f_net) ** 2
    return error, f_net

def backward(intial_weight,x_samples, d_samples, n, m, step, learn_constant,f_net):
    for i in range(n):
        intial_weight[i] += round(learn_constant*(d_samples[step] - f_net) * f_net * x_samples[step][i+1], 3)
    intial_weight[n] += round(learn_constant * (d_samples[step] - f_net) * f_net, 3)
    return intial_weight

def delta_function(intial_weight, x_samples, d_samples, lambda_val, learn_constant, max_error=3, max_epoch=100):
    total_error = 0
    #x_samples = normalized_dataset(x_samples)
    x_samples = normalized_dataset(x_samples)
    m = len(x_samples)
    n = len(intial_weight) - 1
    epoch = 0
    while total_error < max_error or epoch < max_epoch:
        print("Epoch:", epoch + 1)
        total_error = 0
        for step in range(m):
            error, f_net = forward(intial_weight, x_samples, d_samples, n, m, step)
            print("f net:", f_net)
            intial_weight = backward(intial_weight, x_samples, d_samples, n, m, step, learn_constant, f_net)
            print(intial_weight)
            total_error += round(error, 3)
        print("Total Error:", total_error)
        print("---------------------------------------------")
        epoch += 1
    return total_error

intial_weight = [1, -1, 0, 0.5]
x_samples=[[1, -2, 0, -1],
          [0, 1.5, -0.5, -1],
          [-1, 1, 0.5, -1]]

lambda_val = 1
learn_constant = 0.1
max_error = 1
max_epoch =  300
delta_function(intial_weight, x_samples, d_samples, lambda_val, learn_constant, max_error, max_epoch)


@staticmethod
def draw_decision_boundary_line(canvas, nn, width, height, resolution=100):
    # canvas.delete("all")  # Clear canvas

    # Collect points on the decision boundary

    """
    boundary_points = []

    for i in range(resolution):
        x1 = -2 + i * (4 / resolution)
        for j in range(resolution):
            x2 = -2 + j * (4 / resolution)
            input_data = [x1, x2] + [0] * 4  # Fix other inputs to 0

            # Predict class for this point
            output = nn.feed_forward(input_data)
            predicted_class = output.index(max(output))

            # Compare with the neighboring point
            neighbor_data = [x1 + (4 / resolution), x2] + [0] * 4
            neighbor_output = nn.feed_forward(neighbor_data)
            neighbor_class = neighbor_output.index(max(neighbor_output))

            if predicted_class != neighbor_class:  # Class change indicates boundary
                boundary_points.append((x1, x2))

    # Draw the boundary points as a line
    for point in boundary_points:
        x, y = nn.map_to_canvas(point[0], point[1], width, height)
        canvas.create_oval(x - 1, y - 1, x + 1, y + 1, fill="black", outline="black")

# Draw data points
def draw_data_points(canvas, data, labels, width, height):
    for point, label in zip(data, labels):
        canvas_x, canvas_y = nn.map_to_canvas(point[0], point[1], width, height)
        color = "red" if label == 0 else "blue"
        canvas.create_oval(canvas_x - 3, canvas_y - 3, canvas_x + 3, canvas_y + 3, fill=color, outline=color)
"""



    @staticmethod
    def draw_with_matplotlib(canvas, nn):
        fig = Figure(figsize=(10, 8))
        ax = fig.add_subplot(111)

        x_values = list(point[0] for point in nn.input_data)
        y_values = list(point[1] for point in nn.input_data)

        x_min = min(x_values) - 1
        x_max = max(x_values) + 1
        y_min = min(y_values) - 1
        y_max = max(y_values) + 1

        print("x min: ", x_min)
        print("x max: ", x_max)

        x_values = [x_min + (x_max - x_min) * i / 499 for i in range(500)]  # 500 points along x
        y_values = [y_min + (y_max - y_min) * i / 499 for i in range(500)]  # 500 points along y

        # Generate grid points
        grid_points = []
        for x in x_values:
            for y in y_values:
                grid_points.append([x, y])  # Combine x and y into a point

        xx = [[x for x in x_values] for _ in range(500)]  # Each row is a copy of x_values
        yy = [[y for _ in range(500)] for y in y_values]

        #print("grid points: ", grid_points)
        predictions = []
        for grid_point in grid_points:
            prediction = nn.feed_forward(grid_point)
            predictions.append(prediction)

        reshaped_predictions = [
            predictions[row * 500: (row + 1) * 500]
            for row in range(500)
        ]
        #print(f"xx: {x_values}, xx shape {len(x_values)}")
        #print(f"yy: {y_values}, yy shape {len(y_values)}")
        #print(f"predictions: {len(reshaped_predictions)}")

        #plt.figure(figsize=(10, 8))
        ax.contourf(xx, yy, reshaped_predictions, alpha=0.6, cmap='Paired')
        ax.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k', cmap='Paired')
        ax.title('Decision Boundaries for Neural Network with 6 Outputs')
        ax.xlabel('Feature 1')
        ax.ylabel('Feature 2')

        figure = FigureCanvasTkAgg(fig, master=canvas)
        figure.draw()
        figure.get_tk_widget().pack()

    @staticmethod
    def map_to_canvas(x, y, width, height):
        canvas_x = int((x + 2) / 4 * width)
        canvas_y = int((y + 2) / 4 * height)
        return canvas_x, canvas_y



def calculate_axis(weight, bias):
    if weight[0] != 0 and weight[1] != 0:
        x1 = bias / (weight[0] * -1)
        x2 = bias / (weight[1] * -1)
        x1 = 30 * (x1 + 10)
        x2 = 20 * (x2 + 10)
        return x1, x2

    else:
        weight[0] = 1e-5
        weight[1] = 1e-5
        return calculate_axis(weight, bias)

def calculate_eksen(X1, v, bias):
    if v[1] != 0:
        X2 = -(v[0] / v[1]) * X1 - (bias / v[1])
        return X2

    else:
        v[1] = 1e-5
        return calculate_eksen(X1, v)

global line_ids








from tkinter import *
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,
NavigationToolbar2Tk)

# plot function is created for
# plotting the graph in
# tkinter window
def plot():

	# the figure that will contain the plot
	fig = Figure(figsize = (5, 5),
				dpi = 100)

	# list of squares
	y = [i**2 for i in range(101)]

	# adding the subplot
	plot1 = fig.add_subplot(111)

	# plotting the graph
	plot1.plot(y)

	# creating the Tkinter canvas
	# containing the Matplotlib figure
	canvas = FigureCanvasTkAgg(fig,
							master = window)
	canvas.draw()

	# placing the canvas on the Tkinter window
	#canvas.get_tk_widget().pack()

	# creating the Matplotlib toolbar
	toolbar = NavigationToolbar2Tk(canvas,
								window)
	toolbar.update()

	# placing the toolbar on the Tkinter window
	canvas.get_tk_widget().pack()

# the main Tkinter window
window = Tk()

# setting the title
window.title('Plotting in Tkinter')

# dimensions of the main window
window.geometry("500x500")

# button that displays the plot
plot_button = Button(master = window,
					command = plot,
					height = 2,
					width = 10,
					text = "Plot")

# place the button
# in main window
plot_button.pack()

# run the gui
window.mainloop()


def denormalize_data(normalized_data, original_data):
    data_transposed = list(zip(*original_data))
    means = [sum(feature) / len(feature) for feature in data_transposed]
    stds = [((sum((x - mean) ** 2 for x in feature) / len(feature)) ** 0.5) for feature, mean in
            zip(data_transposed, means)]

    # Denormalize each sample
    denormalized_data = [
        [round(x * std + mean, 2) for x, mean, std in zip(sample, means, stds)]
        for sample in normalized_data
    ]
    return denormalized_data




from tkinter import *

root = Tk()

# Use grid for placing 'frame'
frame = Frame(root)
frame.grid(row=0, column=1, padx=10, pady=10, sticky="ns")

# Add a label inside the frame using grid
label1 = Label(frame, text="Label 1")
label1.grid(row=1, column=0, pady=5, padx=5)

root.mainloop()





from tkinter import *

root = Tk()

# Use grid for placing 'frame'
frame = Frame(root)
frame.grid(row=0, column=1, padx=10, pady=10, sticky="ns")

# Add a label inside the frame using grid
label1 = Label(frame, text="Label 1")
label1.grid(row=1, column=0, pady=5, padx=5)

root.mainloop()


class MultiLayer:
    def __init__(self, input_data, neurons_size, layer_size, output_data, learning_rate):
        self.layer_size = layer_size
        self.neurons_size = neurons_size
        self.input_data = input_data
        self.output_data = output_data
        self.learning_rate = learning_rate

        print("inputs: ", self.input_data)
        # self.input_data = normalize_data(self.input_data)
        # self.output_data = one_hot_encode(self.output_data)
        print("outputs: ", self.output_data)
        # Initialize weights and biases
        self.weights = [self.generate_random(neurons_size[i - 1] if i > 0 else len(input_data[0]), neurons_size[i])
                        for i in range(layer_size)]
        print("the weights: ", self.weights)
        print(f"the weight shape is {len(self.weights)}, {len(self.weights[0])}")
        self.biases = [self.generate_bias(neurons_size[i]) for i in range(layer_size)]
        print("the biases: ", self.biases)
        print(f"the bias shape is {len(self.biases)}, {len(self.biases[0])}")

    @staticmethod
    def generate_random(input_size, neuron_size):
        return [[random.random() * 0.9 for _ in range(input_size)] for _ in range(neuron_size)]

    @staticmethod
    def generate_bias(neuron_size):
        return [random.random() * 0.9 for _ in range(neuron_size)]

    @staticmethod
    def relu(net_list):
        return [max(0, net) for net in net_list]

    @staticmethod
    def derive_relu(net_list):
        return [1 if net > 0 else 0 for net in net_list]

    @staticmethod
    def softmax_function(net_output):
        exp_values = [math.exp(net) for net in net_output]
        total = sum(exp_values)
        return [value / total for value in exp_values]

    def momentum_optimizer(self, sample_input, target_output, beta=0.9):
        if not hasattr(self, 'velocity_weights'):
            self.velocity_weights = [
                [[0] * len(neuron_weights) for neuron_weights in layer_weights]
                for layer_weights in self.weights
            ]
            self.velocity_biases = [
                [0] * len(layer_biases) for layer_biases in self.biases
            ]

        deltas = [0] * self.layer_size
        errors = [target - output for target, output in zip(self.output_data, self.layer_outputs[-1])]

        deltas[-1] = [
            error * output * (1 - output) for error, output in zip(errors, self.layer_outputs[-1])
        ]

        for layer in range(self.layer_size - 2, -1, -1):
            deltas[layer] = [
                sum(
                    self.weights[layer + 1][k][j] * deltas[layer + 1][k]
                    for k in range(self.neurons_size[layer + 1])
                ) * (1 if self.layer_nets[layer][j] > 0 else 0)  # ReLU derivative
                for j in range(self.neurons_size[layer])
            ]

        for layer in range(self.layer_size):
            for j in range(len(self.weights[layer])):
                for k in range(len(self.weights[layer][j])):
                    self.velocity_weights[layer][j][k] = (
                            beta * self.velocity_weights[layer][j][k] +
                            self.learning_rate * deltas[layer][j] *
                            (sample_input[k] if layer == 0 else self.layer_outputs[layer - 1][k])
                    )

                    self.weights[layer][j][k] += self.velocity_weights[layer][j][k]

                self.velocity_biases[layer][j] = (
                        beta * self.velocity_biases[layer][j] +
                        self.learning_rate * deltas[layer][j]
                )
                self.biases[layer][j] += self.velocity_biases[layer][j]

        print("Momentum weight: ", self.weights)

    def gradient_optimizer(self):
        # Initialize deltas for each layer
        deltas = [0] * self.layer_size
        errors = [target - output for target, output in zip(self.output_data, self.layer_outputs[-1])]

        # Calculate deltas for the output layer
        deltas[-1] = [
            error * output * (1 - output)  # Derivative of softmax with cross-entropy
            for error, output in zip(errors, self.layer_outputs[-1])
        ]

        # Backpropagate deltas through hidden layers
        for layer in range(self.layer_size - 2, -1, -1):
            deltas[layer] = [
                sum(
                    self.weights[layer + 1][k][j] * deltas[layer + 1][k]
                    for k in range(self.neurons_size[layer + 1])
                ) * self.derive_relu(self.layer_nets[layer])[j]  # ReLU derivative
                for j in range(self.neurons_size[layer])
            ]

        # Update weights and biases
        for layer in range(self.layer_size):
            for j in range(len(self.weights[layer])):
                for k in range(len(self.weights[layer][j])):
                    input_value = self.input_data if layer == 0 else self.layer_outputs[layer - 1]
                    self.weights[layer][j][k] += (
                            self.learning_rate * deltas[layer][j] * input_value[k]
                    )
                # Update biases
                self.biases[layer][j] += self.learning_rate * deltas[layer][j]

        print("Updated weights:", self.weights)
        print("Updated biases:", self.biases)

    def feed_forward(self, sample_input):
        self.layer_outputs = []
        self.layer_nets = []
        current_input = sample_input
        print("current input: ", current_input)
        for layer in range(self.layer_size):
            net = [sum(w * inp for w, inp in zip(weights, current_input)) + bias
                   for weights, bias in zip(self.weights[layer], self.biases[layer])]
            self.layer_nets.append(net)
            output = self.relu(net) if layer < self.layer_size - 1 else self.softmax_function(net)
            self.layer_outputs.append(output)
            current_input = output

        return self.layer_outputs[-1]

    def backward(self, optimizer):
        if optimizer == 'gradient':
            self.gradient_optimizer()
        elif optimizer == 'momentum':
            self.momentum_optimizer()

    def train(self, epochs):
        for epoch in range(epochs):
            print(f"\n--- Epoch {epoch + 1} ---")

            total_loss = 0
            for sample_input in self.input_data:
                self.feed_forward(sample_input)  # İleri yayılım

            self.backward(optimizer='gradient')  # Geri yayılım
            # Loss (ortalama kare hata)
            loss = sum((t - o) ** 2 for t, o in zip(self.output_data, self.layer_outputs[-1])) / len(self.output_data)
            total_loss += loss

            print(f"Average Loss: {total_loss / len(self.input_data)}")
            print("output data: ", self.layer_outputs[-1])
        return self.input_data, self.output_data



import re

regex = "(\d+, \d)"
data = "[12, 2]"

neuron_size = []
matches = re.finditer(regex, data)
for match in matches:
    for value in match.groups():
        print(value.split(","))
        neuron_size = list(map(int, value.split(",")))

print(neuron_size)