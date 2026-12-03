import numpy as np

X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

gates = {
    "OR": np.array([0, 1, 1, 1]),
    "NAND": np.array([1, 1, 1, 0]),
    "XOR": np.array([0, 1, 1, 0])
}


def step(z):
    return 1 if z >= 0 else 0


def train_perceptron(X, y, epochs=20, lr=0.1):
    w = np.zeros(2)
    b = 0

    for epoch in range(epochs):
        for i in range(len(X)):
            z = np.dot(X[i], w) + b
            prediction = step(z)

            error = y[i] - prediction

            w = w + lr * error * X[i]
            b = b + lr * error

    predictions = []

    for i in range(len(X)):
        z = np.dot(X[i], w) + b
        predictions.append(step(z))

    correct = np.array_equal(predictions, y)

    return w, b, predictions, correct


for name, y in gates.items():
    w, b, predictions, correct = train_perceptron(X, y)

    print("\nGate:", name)
    print("Weights:", w)
    print("Bias:", b)
    print("Predictions:", predictions)

    if correct:
        print("Result: Learned correctly")
    else:
        print("Result: Could not learn correctly")
