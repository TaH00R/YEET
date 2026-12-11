import math

import numpy as np

from yeet.ml.network import NeuralNetwork


class Adam:
    def __init__(
        self,
        network: NeuralNetwork,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Invalid learning rate")

        if not 0 <= beta1 < 1:
            raise ValueError("Invalid beta1")

        if not 0 <= beta2 < 1:
            raise ValueError("Invalid beta2")

        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Invalid epsilon")

        self.network = network
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.timestep = 0

        self.weight_m = [np.zeros_like(layer.weights) for layer in network.layers]

        self.weight_v = [np.zeros_like(layer.weights) for layer in network.layers]

        self.bias_m = [np.zeros_like(layer.biases) for layer in network.layers]

        self.bias_v = [np.zeros_like(layer.biases) for layer in network.layers]

    def step(self) -> None:
        for layer in self.network.layers:
            if layer.weight_gradients is None or layer.bias_gradients is None:
                raise RuntimeError("Backward pass required")

            if (
                not np.isfinite(layer.weight_gradients).all()
                or not np.isfinite(layer.bias_gradients).all()
            ):
                raise ValueError("Gradients must be finite")

        self.timestep += 1

        correction1 = 1 - self.beta1**self.timestep
        correction2 = 1 - self.beta2**self.timestep

        for index, layer in enumerate(self.network.layers):
            dw = layer.weight_gradients
            db = layer.bias_gradients

            self.weight_m[index] = (
                self.beta1 * self.weight_m[index] + (1 - self.beta1) * dw
            )

            self.weight_v[index] = (
                self.beta2 * self.weight_v[index] + (1 - self.beta2) * dw**2
            )

            self.bias_m[index] = self.beta1 * self.bias_m[index] + (1 - self.beta1) * db

            self.bias_v[index] = (
                self.beta2 * self.bias_v[index] + (1 - self.beta2) * db**2
            )

            mw = self.weight_m[index] / correction1
            vw = self.weight_v[index] / correction2

            mb = self.bias_m[index] / correction1
            vb = self.bias_v[index] / correction2

            layer.weights -= self.learning_rate * mw / (np.sqrt(vw) + self.epsilon)

            layer.biases -= self.learning_rate * mb / (np.sqrt(vb) + self.epsilon)

            layer.weight_gradients = None
            layer.bias_gradients = None
            layer.inputs = None
            layer.z = None
            layer.output = None
