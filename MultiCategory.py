
class MultiCategory:
    def __init__(self, output_data, input_data, weights, learning_rate, bias, epochs):
        self.epochs = epochs
        self.output_data = output_data
        self.input_data = input_data
        self.weights = weights
        self.learning_rate = learning_rate
        self.bias = bias
        current_input = self.input_data

    def feed_forward(self, sample_input, sample_output):
        current_input = sample_input
        net = [sum(w * inp for w, inp in zip(weight, current_input)) + self.bias
               for weight in self.weights]

        output = list(map(lambda x: 1 if x > 0 else 0, net))
        error = [1/2 *(origin_output - forward_output) ** 2 for origin_output, forward_output in zip(sample_output, output)]
        return error, output

    def backward(self, original_output, forward_output, current_input):
        weight_index = [index for index in range(len(original_output))
                        if original_output[index] == forward_output[index]]
        print("index: ", weight_index)
        print("before operation: ", self.weights)
        for i in weight_index:
            self.weights[i] = [self.learning_rate * (original_output[index] - forward_output[index]) * forward_output[index] * current_input[index]
                               for index in range(len(current_input))]

        print("updated weight: ", self.weights)

    def train(self):

        for epoch in range(self.epochs):
            print(f"\n--- Epoch {epoch + 1} ---")

            for index in range(len(self.input_data)):
                error, output = self.feed_forward(self.input_data[index], self.output_data[index])
                self.backward(self.output_data[index], output, self.input_data[index])
                total_error = sum(error)
                print("Total error: ", total_error)

x_list = [[10, 2, -5],
          [2, -5, 5],
          [-1, -1, -1]]

d_list = [[1, -1, -1],
          [-1, 1, -1],
          [-1, -1, 1]]

w_list = [[1, 0, 1],
          [-2, -1, 3],
          [0, 2, -1]]
c = 1 / 2
bias = -1
epochs = 2

multi = MultiCategory(d_list, x_list, w_list, c, bias, epochs)
multi.train()

# arayüz eklemeye unutma