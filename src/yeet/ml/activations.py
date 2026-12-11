import numpy as np
from numpy.typing import NDArray


def relu(x: NDArray) -> NDArray:
    return np.maximum(0, x)


def relu_derivative(x: NDArray) -> NDArray:
    return (x > 0).astype(np.float64)


def sigmoid(x: NDArray) -> NDArray:
    return np.exp(-np.logaddexp(0, -x))


def sigmoid_derivative(x: NDArray) -> NDArray:
    activated = sigmoid(x)
    return activated * (1 - activated)


def tanh(x: NDArray) -> NDArray:
    return np.tanh(x)


def tanh_derivative(x: NDArray) -> NDArray:
    return 1 - np.tanh(x) ** 2


def linear(x: NDArray) -> NDArray:
    return x


def linear_derivative(x: NDArray) -> NDArray:
    return np.ones_like(x, dtype=np.float64)
