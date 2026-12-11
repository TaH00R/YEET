import time

import numpy as np

from yeet.ml.activations import (
    linear,
    linear_derivative,
    relu,
    relu_derivative,
    sigmoid,
    sigmoid_derivative,
    tanh,
    tanh_derivative,
)
from yeet.ml.gradient_check import check_gradients
from yeet.ml.layers import Dense
from yeet.ml.network import NeuralNetwork


def main() -> None:
    rng = np.random.default_rng(100)

    inputs = rng.uniform(
        -1.0,
        1.0,
        size=(8, 3),
    )

    targets = rng.uniform(
        -1.0,
        1.0,
        size=(8, 1),
    )

    activations = [
        ("ReLU", relu, relu_derivative),
        ("Sigmoid", sigmoid, sigmoid_derivative),
        ("Tanh", tanh, tanh_derivative),
        ("Linear", linear, linear_derivative),
    ]

    total_checked = 0
    total_passed = 0

    print("========== GRADIENT VERIFICATION ==========")

    for name, activation, derivative in activations:
        network = NeuralNetwork(
            [
                Dense(
                    3,
                    8,
                    activation=activation,
                    activation_derivative=derivative,
                    seed=42,
                ),
                Dense(
                    8,
                    4,
                    activation=activation,
                    activation_derivative=derivative,
                    seed=43,
                ),
                Dense(
                    4,
                    1,
                    activation=linear,
                    activation_derivative=linear_derivative,
                    seed=44,
                ),
            ]
        )

        start = time.perf_counter()

        result = check_gradients(
            network,
            inputs,
            targets,
        )

        elapsed = time.perf_counter() - start

        total_checked += result.parameters_checked
        total_passed += result.passed_parameters

        print(f"\nACTIVATION: {name}")
        print(f"Parameters: {result.parameters_checked}")
        print(f"Passed: {result.passed_parameters}")
        print(f"Failed: {result.failed_parameters}")

        print(f"Maximum absolute error: {result.maximum_absolute_error:.12e}")

        print(f"Mean absolute error: {result.mean_absolute_error:.12e}")

        print(f"Maximum relative error: {result.maximum_relative_error:.12e}")

        print(f"Elapsed: {elapsed * 1000:.3f} ms")
        print(f"Result: {'PASS' if result.passed else 'FAIL'}")

    print(f"\nTotal gradients verified: {total_passed}/{total_checked}")

    print("========== VERIFICATION COMPLETE ==========")

    if total_passed != total_checked:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
