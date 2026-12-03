import numpy as np

np.random.seed(7)

layer_sizes = [3, 4, 3, 2]
X = np.random.rand(6, 3)


def init_params(layer_sizes, seed):
    np.random.seed(seed)

    params = {}

    for i in range(1, len(layer_sizes)):
        params["W" + str(i)] = np.random.randn(
            layer_sizes[i-1], layer_sizes[i]
        ) * 0.5

        params["b" + str(i)] = np.zeros((1, layer_sizes[i]))

    return params


def relu(z):
    return np.maximum(0, z)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def softmax(z):
    exp_values = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)


def forward(X, params, activation="relu"):
    cache = {}

    A = X
    cache["A0"] = A

    for i in range(1, 4):
        W = params["W" + str(i)]
        b = params["b" + str(i)]

        Z = np.dot(A, W) + b
        cache["Z" + str(i)] = Z

        if i == 3:
            A = softmax(Z)
        elif activation == "relu":
            A = relu(Z)
        else:
            A = sigmoid(Z)

        cache["A" + str(i)] = A

        print("Layer", i)
        print("Z shape:", Z.shape)
        print("A shape:", A.shape)

    return A, cache


def count_hidden_zeros(cache):
    zeros = 0

    for i in range(1, 3):
        zeros += np.sum(cache["A" + str(i)] == 0)

    return zeros


params = init_params(layer_sizes, 7)

print("INPUT SHAPE:", X.shape)

print("\nPARAMETER SHAPES")

total_parameters = 0

for i in range(1, 4):
    W = params["W" + str(i)]
    b = params["b" + str(i)]

    print("W" + str(i), ":", W.shape)
    print("b" + str(i), ":", b.shape)

    n, m = W.shape
    count = n * m + m

    total_parameters += count

    print("Parameters:", n, "*", m, "+", m, "=", count)

print("\nTotal Parameters =", total_parameters)

print("\n========== RELU ACTIVATION ==========")

output_relu, cache_relu = forward(X, params, "relu")

print("\nOutput Probabilities:")
print(output_relu)

print("\nPredicted Classes:")
print(np.argmax(output_relu, axis=1))

print("\nRow Sums:")
print(np.sum(output_relu, axis=1))

print("\nHidden Values Exactly Zero:")
print(count_hidden_zeros(cache_relu))


print("\n========== SIGMOID ACTIVATION ==========")

output_sigmoid, cache_sigmoid = forward(X, params, "sigmoid")

print("\nOutput Probabilities:")
print(output_sigmoid)

print("\nPredicted Classes:")
print(np.argmax(output_sigmoid, axis=1))

print("\nRow Sums:")
print(np.sum(output_sigmoid, axis=1))

print("\nHidden Values Exactly Zero:")
print(count_hidden_zeros(cache_sigmoid))

