import numpy as np

from yeet.ml.activations import linear, relu, sigmoid, tanh
from yeet.ml.neuron import Neuron


def main() -> None:
    inputs = np.array([0.6, 0.8, 0.4])

    weights = np.array([0.5, 0.9, -0.7])

    bias = 0.1

    print("========== FIRST NEURON ==========")
    print(f"Inputs: {inputs}")
    print(f"Weights: {weights}")
    print(f"Bias: {bias}")

    z = np.dot(weights, inputs) + bias

    print(f"Weighted sum: {z:.6f}")
    print()

    activations = {
        "Linear": linear,
        "ReLU": relu,
        "Sigmoid": sigmoid,
        "Tanh": tanh,
    }

    for name, activation in activations.items():
        neuron = Neuron(
            weights=weights,
            bias=bias,
            activation=activation,
        )

        output = neuron.forward(inputs)

        print(f"{name:8s}: {output:.6f}")

    print("\n========== EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    main()
