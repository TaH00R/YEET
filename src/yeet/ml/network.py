from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from yeet.ml.layers import Dense
from yeet.ml.losses import mse, mse_derivative


class NeuralNetwork:
    def __init__(self, layers: list[Dense]) -> None:
        if not layers:
            raise ValueError("Network must contain at least one layer")

        for previous, current in pairwise(layers):
            if previous.output_size != current.input_size:
                raise ValueError("Layer dimensions are incompatible")

        self.layers = list(layers)

    @property
    def parameter_count(self) -> int:
        return sum(layer.parameter_count for layer in self.layers)

    def forward(self, inputs: NDArray) -> NDArray:
        output = np.asarray(inputs, dtype=np.float64)

        for layer in self.layers:
            output = layer.forward(output)

        return output

    def backward(self, gradient: NDArray) -> NDArray:
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)

        return gradient

    def step(self, learning_rate: float) -> None:
        for layer in self.layers:
            layer.step(learning_rate)

    def train_step(
        self,
        inputs: NDArray,
        targets: NDArray,
        learning_rate: float,
    ) -> float:
        predictions = self.forward(inputs)

        loss = mse(predictions, targets)

        gradient = mse_derivative(predictions, targets)

        self.backward(gradient)

        self.step(learning_rate)

        return loss
