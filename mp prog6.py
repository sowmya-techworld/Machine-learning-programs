import numpy as np

# Input data
X = np.array([[0,0], [0,1], [1,0], [1,1]])

# Target values
y_AND = np.array([0,0,0,1])
y_OR = np.array([0,1,1,1])

# Step function
def step(x):
    return 1 if x >= 0 else 0

# Training perceptron
def train_perceptron(X, y, lr=0.1, epochs=10):
    weights = np.zeros(2)
    bias = 0

    for _ in range(epochs):
        for xi, target in zip(X, y):
            pred = step(np.dot(xi, weights) + bias)
            error = target - pred
            weights += lr * error * xi
            bias += lr * error

    return weights, bias

# Testing function
def test(X, y, weights, bias, name):
    print(name, "Results:")
    for xi, target in zip(X, y):
        pred = step(np.dot(xi, weights) + bias)
        print("Input:", xi, "Target:", target,
              "Predicted:", pred)

# AND gate
w, b = train_perceptron(X, y_AND)
test(X, y_AND, w, b, "AND")

# OR gate
w, b = train_perceptron(X, y_OR)
test(X, y_OR, w, b, "OR")