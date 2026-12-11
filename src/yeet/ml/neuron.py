from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from yeet.ml.activations import relu


class Neuron:
    def __init__(
        self,
        weights: NDArray,
        bias: float = 0.0,
        activation: Callable[[NDArray], NDArray] = relu,
    ) -> None:
        weights = np.asarray(weights, dtype=np.float64)

        if weights.ndim != 1 or weights.size == 0:
            raise ValueError("Weights must be a non-empty vector")

        if not np.isfinite(weights).all():
            raise ValueError("Weights must be finite")

        if not np.isfinite(bias):
            raise ValueError("Bias must be finite")

        self.weights = weights.copy()
        self.bias = float(bias)
        self.activation = activation

    def forward(self, inputs: NDArray) -> float:
        inputs = np.asarray(inputs, dtype=np.float64)

        if inputs.shape != self.weights.shape:
            raise ValueError("Input and weight dimensions must match")

        if not np.isfinite(inputs).all():
            raise ValueError("Inputs must be finite")

        z = np.dot(self.weights, inputs) + self.bias

        return float(self.activation(np.asarray(z)))
