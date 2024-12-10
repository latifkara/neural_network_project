import random
import math
import tkinter as tk
from tkinter.ttk import *
import matplotlib.pyplot as plt
import matplotlib.backends.backend_tkagg as tkagg


def normalize_data(data):
    data = list(zip(*data))
    means = [sum(feature) / len(feature) for feature in data]
    stds = [((sum((x - mean) ** 2 for x in feature) / len(feature)) ** 0.5) for feature, mean in
            zip(data, means)]

    print("means: ", means)
    print("std: ", stds)

    normalized_data = [
        [round((x- means[index]) / stds[index], 2) if stds[index] != 0
         else round((x- means[index]) / 1, 2)  for x in data[index]]
        for index in range(len(data))
    ]
    normalized_data = list(zip(*normalized_data))
    return normalized_data


def one_hot_encode(labels):
    unique_labels = list(set(labels))

    # Etiketlerin her biri için one-hot encode oluşturmak
    one_hot_encoded = []
    for label in labels:
        # Bir etiketin one-hot encoding'ini oluştur
        encoding = [1 if label == unique_label else 0 for unique_label in unique_labels]
        one_hot_encoded.append(encoding)

    return one_hot_encoded


def draw_decision_boundary(canvas, model, width, height, ax, input_data):
    colors = ['black', 'red', 'blue', 'yellow']

    x_vals = [i for i in range(-10, 11)]
    y_vals = [i for i in range(-10, 11)]
    print(x_vals)
    grid_x, grid_y = [], []
    predictions = []

    for x in x_vals:
        for y in y_vals:
            point = [x, y]
            point_normalized = normalize_data([point])
            output = model.feed_forward(point_normalized[0])
            predicted_class = max(range(len(output)), key=lambda i: output[i])
            grid_x.append(x)
            grid_y.append(y)
            predictions.append(predicted_class)

    xx, yy = zip(*[(grid_x[i], grid_y[i]) for i in range(len(grid_x))])
    xx = [xx[i:i + len(y_vals)] for i in range(0, len(xx), len(y_vals))]
    yy = [yy[i:i + len(y_vals)] for i in range(0, len(yy), len(y_vals))]
    predictions = [predictions[i:i + len(y_vals)] for i in range(0, len(predictions), len(y_vals))]

    ax.clear()
    ax.contourf(xx, yy, predictions, cmap='coolwarm', alpha=0.8)

    # Visualize input data
    for idx, (x, y) in enumerate(zip(input_data[0], input_data[1])):
        target_class = int(target_list[idx]) - 1
        color = colors[target_class] if target_class < len(colors) else 'gray'
        ax.scatter(x, y, color=color, s=30, edgecolor='black')

    ax.set_title('Decision Boundary')
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')

    canvas.draw()

def predict_2d(model, X):
    predictions = []
    for sample in X:
        predict = model.feed_forward(sample)
        predict = [1 if val == max(predict) else 0 for val in predict]  # Argmax benzeri
        predictions.append(predict)
    return predictions
def reshape(data, shape):
    rows, cols = shape
    if len(data) != rows * cols:
        raise ValueError(f"Data size ({len(data)}) and target shape ({rows}x{cols}) mismatch.")
    reshaped = []
    index = 0
    for _ in range(rows):
        reshaped.append(data[index:index + cols])
        index += cols
    return reshaped


def decision_boundary_test(model, input_data, output):
    # İlk iki özelliği kullanarak x1 ve x2 oluştur
    x1, x2 = zip(*[(row[0], row[1]) for row in input_data])  # İlk iki elemanı alıyoruz

    x1_min, x1_max = min(x1) - 0.5, max(x1) + 0.5
    x2_min, x2_max = min(x2) - 0.5, max(x2) + 0.5

    # 100 eşit aralıkta x1 ve x2 değerleri oluştur
    x1_vals = [(x1_min + i * (x1_max - x1_min) / 99) for i in range(100)]
    x2_vals = [(x2_min + i * (x2_max - x2_min) / 99) for i in range(100)]

    # Meshgrid oluştur (kontür çizimi için)
    xx1 = [[x for x in x1_vals] for _ in range(100)]
    xx2 = [[x for _ in x1_vals] for x in x2_vals]

    # xx1 ve xx2'yi düzleştir
    xx1_flat = [x for row in xx1 for x in row]
    xx2_flat = [x for row in xx2 for x in row]

    # Verilen grid kombinasyonları
    combined = [[xx1_flat[i], xx2_flat[i]] for i in range(len(xx1_flat))]

    # Modeli kullanarak tahminler yap
    Z = predict_2d(model, combined)

    # Z'yi yeniden şekillendir
    xx1_shape = (100, 100)
    Z_reshaped = reshape(Z, xx1_shape)
    Z_reshaped = [[row.index(max(row)) for row in sublist] for sublist in Z_reshaped]  # Argmax kullanımı

    # Çıktı sınıf etiketlerine dönüştür
    output_labels = [max(o) for o in output]

    # Karar sınırını çiz
    plt.contourf(xx1, xx2, Z_reshaped, alpha=0.3, cmap="coolwarm")
    plt.scatter(x1, x2, c=output_labels, cmap="coolwarm", edgecolor="k")
    plt.xlabel('X1')
    plt.ylabel('X2')
    plt.title('Decision Boundary for 2D Projection')
    plt.show()


class MultiLayer:
    def __init__(self, input_data, neurons_size, layer_size, output_data, learning_rate):
        self.layer_size = layer_size
        self.neurons_size = neurons_size
        self.input_data = input_data
        self.output_data = output_data
        self.learning_rate = learning_rate

        self.input_data = normalize_data(self.input_data)
        print("inputs: ", self.input_data)
        #self.output_data = one_hot_encode(self.output_data)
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


    def momentum_optimizer(self, sample_input, beta=0.9):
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

    def gradient_optimizer(self, sample_input, target_output):
        deltas = [0] * self.layer_size
        print("target output: ", target_output)
        print("forward output: ", self.layer_outputs[-1])

        # Sadece bu örneğe ait hedef ve çıktı farkını hesapla
        errors = [target_val - output_val for target_val, output_val in zip(target_output, self.layer_outputs[-1])]

        # Çıkış katmanı için delta hesabı
        deltas[-1] = [
            error * output * (1 - output)
            for error, output in zip(errors, self.layer_outputs[-1])
        ]

        # Gizli katmanlar için delta hesabı
        for layer in range(self.layer_size - 2, -1, -1):
            deltas[layer] = [
                sum(self.weights[layer + 1][k][j] * deltas[layer + 1][k] for k in range(self.neurons_size[layer + 1]))
                * (1 if self.layer_nets[layer][j] > 0 else 0)  # ReLU'nun türevi
                for j in range(self.neurons_size[layer])
            ]

        # Ağırlıklar ve bias'ların güncellenmesi
        for layer in range(self.layer_size):
            for j in range(len(self.weights[layer])):
                for k in range(len(self.weights[layer][j])):
                    self.weights[layer][j][k] += self.learning_rate * deltas[layer][j] * \
                                                 (sample_input[k] if layer == 0 else self.layer_outputs[layer - 1][k])
                self.biases[layer][j] += self.learning_rate * deltas[layer][j]

    def feed_forward(self, sample_input):
            self.layer_outputs = []
            self.layer_nets = []
            current_input = sample_input
            #print("current input: ", current_input)
            for layer in range(self.layer_size):
                net = [sum(w * inp for w, inp in zip(weights, current_input)) + bias
                       for weights, bias in zip(self.weights[layer], self.biases[layer])]
                self.layer_nets.append(net)
                output = self.relu(net) if layer < self.layer_size - 1 else self.softmax_function(net)
                self.layer_outputs.append(output)
                current_input = output

            return self.layer_outputs[-1]

    def backward(self, sample_input, target_output, optimizer):
        if optimizer == 'gradient':
            self.gradient_optimizer(sample_input, target_output)
        elif optimizer == 'momentum':
            self.momentum_optimizer(sample_input)

    def train(self, epochs):
        for epoch in range(epochs):
            print(f"\n--- Epoch {epoch + 1} ---")

            total_loss = 0
            for sample_input, target_output in zip(self.input_data, self.output_data):
                self.feed_forward(sample_input)  # İleri yayılım
                self.backward(sample_input, target_output, optimizer='gradient')  # Geri yayılım

                # Loss (ortalama kare hata)
                loss = sum((t - o) ** 2 for t, o in zip(target_output, self.layer_outputs[-1])) / len(target_output)
                total_loss += loss

            print(f"Average Loss: {total_loss / len(self.input_data)}")
            return self.input_data


# input_data = [[0.72, 1.09, -0.59], [1.21, 0.3, -1.21]]
# output_data = [[1, 0], [0, 1]]

# model = MultiLayer(input_data, neurons_size=[3, 2], layer_size=2, output_data=output_data, learning_rate=0.01)
# input_data = model.train(epochs=10)
# print(input_data)
# decision_boundary_test(model, input_data, output_data)


# input_data = [[0.72, 1.09, 1.09, -0.59, -1.34, -0.97], [1.21, 0.3, -1.21, 1.21, -0.3, -1.21]]
# output = [0, 0, 0, 1, 1, 1]
# multi_layer = MultiLayer(input_data, [12, 6], 2, output, 0.1)
# multi_layer.train(5)
# decision_boundary_test(multi_layer, input_data, output)



learning_rate = 0.1
global epochs, combo_list
combo_list = list(range(2))
all_input_list = []
x1_input_data = []
x2_input_data = []
target_list = []


def canvas_draw(event):
    combo_get = int(combobox.get())
    colors = ['black', 'red', 'blue', 'yellow']
    print("canvas draw")
    x, y = event.x, event.y

    x1 = int((x / 30) - 10)
    x2 = int(10 - (y / 20))
    print("x1, x2", x1, x2)

    X = [x1, x2]
    all_input_list.append(X)

    target_list.append(combo_get)

    canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=colors[combo_get - 1])
    return all_input_list


def get_values(neurons, target):
    global neuron_size, layer_size, epochs
    epochs = int(entry2.get())
    neuron_size = list(map(int, neurons.get().split()))
    layer_size = len(neuron_size)


def draw_points(event):
    canvas.bind("<Button-1>", lambda event: canvas_draw(event))

def process_entry(*args):
    global combo_list
    try:
        number = int(str_value.get())
        combo_list = list(range(number))
        combobox["values"] = combo_list
        print(f"number {number}")

    except ValueError:
        print("Please enter a valid number.")

window = tk.Tk()
window.title("Multi Layer")

canvas_width = 600
canvas_height = 400
canvas = tk.Canvas(window, width=canvas_width, height=canvas_height, bg="white")
canvas.grid(row=0, column=0)

center_x = canvas_width // 2
center_y = canvas_height // 2

canvas.create_line(0, center_y, canvas_width, center_y, fill="black", width=2)
canvas.create_line(center_x, 0, center_x, canvas_height, fill="black", width=2)

frame = tk.Frame(window, bg='lightblue')
frame.grid(row=0, column=1, padx=10, pady=10, sticky="ns")

frame_entry_combo = tk.Frame(frame, bg='lightblue')
frame_entry_combo.grid(row=1, column=0, columnspan=2, pady=5)

button1 = tk.Button(frame, text='Select Values', command = lambda: get_values(entry4, combobox))
button2 = tk.Button(frame, text="Training", command=lambda: MultiLayer(all_input_list, neuron_size, layer_size, target_list, learning_rate).train(epochs))

# Labels
label1 = Label(frame, text="Class Size")
label1.grid(row=0, column=0, sticky="nw", pady=2, padx=5)

label2 = Label(frame, text="Classes")
label2.grid(row=0, column=1, sticky="w", pady=2)

label3 = Label(frame, text="Epochs")
label3.grid(row=2, column=0, pady=2, padx=5)

label4 = Label(frame, text="Hidden Layer Size")
label4.grid(row=6, column=0, sticky="nw", pady=2, padx=5)

# Entry and Combobox inside frame_entry_combo
str_value = tk.StringVar()
str_value.trace("w", process_entry)
entry1 = tk.Entry(frame_entry_combo, font=('calibre',10,'normal'), textvariable=str_value)
entry1.grid(row=0, column=0, padx=5, pady=5)

combobox = Combobox(frame_entry_combo, values=combo_list, state='readonly')
combobox.bind('<<ComboboxSelected>>', draw_points)
combobox.grid(row=0, column=1, padx=5, pady=5)

# Entry2
entry2 = tk.Entry(frame, font=('calibre',10,'normal'))
entry2.grid(row=3, column=0, columnspan=2, pady=5)

# Buttons
button1.grid(row=4, column=0, columnspan=2, pady=5)

button2.grid(row=5, column=0, columnspan=2, pady=5)

# Entry4
entry4 = Entry(frame, font=('calibre',10,'normal'), width=40)
entry4.grid(row=7, column=0, columnspan=2, pady=5)

window.mainloop()
