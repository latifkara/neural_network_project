import math

class SingleLayer:
    def __init__(self, initial_weight, input_data, output_data, dimension, lambda_value, learning_rate, epochs):
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.lambda_value = lambda_value
        self.initial_weight = initial_weight
        self.dimension = dimension
        self.input_data = input_data
        self.output_data = output_data

        self.input_data = self.normalize_data(self.input_data)

    @staticmethod
    def normalize_data(data):
        data_transposed = list(zip(*data))
        means = [sum(feature) / len(feature) for feature in data_transposed]
        stds = [((sum((x - mean) ** 2 for x in feature) / len(feature)) ** 0.5) for feature, mean in
                zip(data_transposed, means)]

        # Normalize each sample
        normalized_data = [
            [round((x - mean) / std, 2) if std != 0 else round((x - mean) / 1, 2) for x, mean, std in zip(sample, means, stds)]
            for sample in data
        ]
        return normalized_data

    @staticmethod
    def sigmoid_function(lambda_value, net):
        exp = - lambda_value * net
        return (2 / (1 + math.exp(exp))) - 1

    @staticmethod
    def activation_function(lambda_value, net):
        return round(1 / 2 * (1 - SingleLayer.sigmoid_function(lambda_value, net) ** 2), 3)

    def feed_forward(self, output_data):
        net = sum([x * w for data in self.input_data for x, w in zip(data, self.initial_weight)])
        output = self.activation_function(self.lambda_value, net)
        error = 1/2 * (output_data - output) ** 2
        return error, output

    def backward(self, output_data, output):
        self.initial_weight = [self.learning_rate * (output_data - output) * output * self.input_data[index]
                            for index in range(len(self.input_data))]
        print("new update: ", self.initial_weight)
        return self.initial_weight

    def train(self):
        for epoch in range(self.epochs):
            print(f"\n--- Epoch {epoch + 1} ---")
            total_loss = 0
            for value in self.output_data:
                error, output = self.feed_forward(value)
                self.backward(value, output)
                print("Error: ", error)

intial_weight = [1, -1, 0, 0.5]
x_samples=[[1, -2, 1, -1],
          [1.2, 1.5, -0.5, -1],
          [-1, 1, 0.5, -1]]

d_samples=[-1, -1, 1]
dimension = 0
epochs = 2
lambda_value = 1
learning_rate = 0.1


single = SingleLayer(intial_weight, x_samples, d_samples, dimension, lambda_value, learning_rate, epochs)
single.train()


