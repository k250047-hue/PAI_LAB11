import math

def neuron(x, w, b, activation):
    z = 0

    for i in range(len(x)):
        z += x[i] * w[i]

    z = z + b

    if activation == "sigmoid":
        output = 1 / (1 + math.exp(-z))

    elif activation == "tanh":
        output = math.tanh(z)

    elif activation == "relu":
        output = max(0, z)

    else:
        return "Invalid activation function"

    return z, output


x = [0.6, -0.3, 0.8, 0.1]
w = [0.5, 0.9, -0.4, 0.7]
b = -0.2

activations = ["sigmoid", "tanh", "relu"]

for activation in activations:
    z, output = neuron(x, w, b, activation)

    print("Activation:", activation)
    print("Z =", z)
    print("Output =", output)
    print()
