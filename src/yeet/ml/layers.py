import math
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from yeet.ml.activations import relu, relu_derivative


class Dense:
    def __init__(
        self,
        input_size: int,
        output_size: int,
        activation: Callable = relu,
        activation_derivative: Callable = relu_derivative,
        seed: int | None = None,
    ) -> None:
        if type(input_size) is not int or input_size <= 0:
            raise ValueError("Input size must be a positive integer")

        if type(output_size) is not int or output_size <= 0:
            raise ValueError("Output size must be a positive integer")

        self.input_size = input_size
        self.output_size = output_size

        rng = np.random.default_rng(seed)

        self.weights = rng.normal(
            loc=0.0,
            scale=np.sqrt(2.0 / input_size),
            size=(input_size, output_size),
        )

        self.biases = np.zeros(output_size, dtype=np.float64)

        self.activation = activation
        self.activation_derivative = activation_derivative

        self.inputs: NDArray | None = None
        self.z: NDArray | None = None
        self.output: NDArray | None = None

        self.weight_gradients: NDArray | None = None
        self.bias_gradients: NDArray | None = None

    @property
    def parameter_count(self) -> int:
        return self.weights.size + self.biases.size

    def forward(self, inputs: NDArray) -> NDArray:
        inputs = np.asarray(inputs, dtype=np.float64)

        if inputs.ndim != 2:
            raise ValueError("Expected a two-dimensional input batch")

        if inputs.shape[1] != self.input_size:
            raise ValueError("Input dimensions do not match layer")

        if inputs.shape[0] == 0:
            raise ValueError("Input batch must not be empty")

        if not np.isfinite(inputs).all():
            raise ValueError("Inputs must be finite")

        self.inputs = inputs.copy()
        self.z = inputs @ self.weights + self.biases
        self.output = self.activation(self.z)

        self.weight_gradients = None
        self.bias_gradients = None

        return self.output

    def backward(self, gradient: NDArray) -> NDArray:
        if self.inputs is None or self.z is None:
            raise RuntimeError("Forward pass required before backward")

        gradient = np.asarray(gradient, dtype=np.float64)

        if gradient.shape != self.z.shape:
            raise ValueError("Gradient dimensions do not match layer")

        if not np.isfinite(gradient).all():
            raise ValueError("Gradients must be finite")

        delta = gradient * self.activation_derivative(self.z)

        self.weight_gradients = self.inputs.T @ delta
        self.bias_gradients = np.sum(delta, axis=0)

        input_gradients = delta @ self.weights.T

        return input_gradients

    def step(self, learning_rate: float) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Learning rate must be finite and positive")

        if self.weight_gradients is None or self.bias_gradients is None:
            raise RuntimeError("Backward pass required before update")

        self.weights -= learning_rate * self.weight_gradients
        self.biases -= learning_rate * self.bias_gradients

        self.weight_gradients = None
        self.bias_gradients = None
        self.inputs = None
        self.z = None
        self.output = None
