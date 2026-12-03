import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

digits = load_digits()

X = digits.data
y = digits.target

print("Number of Samples:", X.shape[0])
print("Number of Features:", X.shape[1])
print("Number of Classes:", len(np.unique(y)))

print("X Shape:", X.shape)
print("Y Shape:", y.shape)

plt.figure(figsize=(10, 3))

for i in range(5):
    plt.subplot(1, 5, i + 1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title("Label: " + str(y[i]))
    plt.axis("off")

plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

architectures = [(10,), (64,), (128, 64), (256, 128, 64)]

models = {}

for size in architectures:

    model = MLPClassifier(
        hidden_layer_sizes=size,
        max_iter=500,
        random_state=42
    )

    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    total_parameters = 0

    for w, b in zip(model.coefs_, model.intercepts_):
        total_parameters += w.size + b.size

    training_time = end - start

    models[size] = model

    print("\nArchitecture:", size)
    print("Test Accuracy:", accuracy)
    print("Total Parameters:", total_parameters)
    print("Training Time:", training_time, "seconds")


model = models[(128, 64)]

print("\nWeight and Bias Shapes")

for i in range(len(model.coefs_)):

    print("\nLayer", i + 1)
    print("Weight Shape:", model.coefs_[i].shape)
    print("Bias Shape:", model.intercepts_[i].shape)

print("\nComplete Data Flow")
print("64 -> 128 -> 64 -> 10")


def manual_predict_proba(X, model):

    A = X

    for i in range(len(model.coefs_) - 1):

        W = model.coefs_[i]
        b = model.intercepts_[i]

        Z = np.dot(A, W) + b

        A = np.maximum(0, Z)

    W = model.coefs_[-1]
    b = model.intercepts_[-1]

    Z = np.dot(A, W) + b

    exp_values = np.exp(
        Z - np.max(Z, axis=1, keepdims=True)
    )

    probabilities = exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )

    return probabilities


X_first5 = X_test[:5]

manual_probs = manual_predict_proba(X_first5, model)

sklearn_probs = model.predict_proba(X_first5)

print("\nManual Probabilities:")
print(manual_probs)

print("\nScikit-learn Probabilities:")
print(sklearn_probs)

print("\nAre Both Results Equal?")
print(np.allclose(manual_probs, sklearn_probs))

print("\nPredicted Classes:")
print(np.argmax(manual_probs, axis=1))

print("\nActual Classes:")
print(y_test[:5])
