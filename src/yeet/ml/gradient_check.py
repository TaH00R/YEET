import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from yeet.ml.losses import mse, mse_derivative
from yeet.ml.network import NeuralNetwork


@dataclass(frozen=True, slots=True)
class GradientCheckResult:
    parameters_checked: int
    passed_parameters: int
    failed_parameters: int
    maximum_absolute_error: float
    mean_absolute_error: float
    maximum_relative_error: float
    passed: bool


def check_gradients(
    network: NeuralNetwork,
    inputs: NDArray,
    targets: NDArray,
    epsilon: float = 1e-5,
    absolute_tolerance: float = 1e-7,
    relative_tolerance: float = 1e-5,
) -> GradientCheckResult:
    for value in (
        epsilon,
        absolute_tolerance,
        relative_tolerance,
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("Gradient check values must be finite and positive")

    predictions = network.forward(inputs)

    network.backward(mse_derivative(predictions, targets))

    parameters = []

    for layer in network.layers:
        parameters.append(
            (
                layer.weights,
                layer.weight_gradients.copy(),
            )
        )

        parameters.append(
            (
                layer.biases,
                layer.bias_gradients.copy(),
            )
        )

    absolute_errors = []
    relative_errors = []
    passed_parameters = 0
    failed_parameters = 0

    for values, analytical_gradients in parameters:
        for index in np.ndindex(values.shape):
            original = float(values[index])

            try:
                values[index] = original + epsilon

                positive_loss = mse(
                    network.forward(inputs),
                    targets,
                )

                values[index] = original - epsilon

                negative_loss = mse(
                    network.forward(inputs),
                    targets,
                )
            finally:
                values[index] = original

            numerical = (positive_loss - negative_loss) / (2.0 * epsilon)

            analytical = float(analytical_gradients[index])

            absolute_error = abs(numerical - analytical)

            denominator = max(
                abs(numerical) + abs(analytical),
                1e-12,
            )

            relative_error = absolute_error / denominator

            absolute_errors.append(absolute_error)
            relative_errors.append(relative_error)

            if (
                absolute_error <= absolute_tolerance
                or relative_error <= relative_tolerance
            ):
                passed_parameters += 1
            else:
                failed_parameters += 1

    predictions = network.forward(inputs)

    network.backward(mse_derivative(predictions, targets))

    return GradientCheckResult(
        parameters_checked=len(absolute_errors),
        passed_parameters=passed_parameters,
        failed_parameters=failed_parameters,
        maximum_absolute_error=max(absolute_errors),
        mean_absolute_error=float(np.mean(absolute_errors)),
        maximum_relative_error=max(relative_errors),
        passed=failed_parameters == 0,
    )
