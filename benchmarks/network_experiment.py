import numpy as np

from yeet.ml.activations import linear, linear_derivative
from yeet.ml.layers import Dense
from yeet.ml.network import NeuralNetwork


def main() -> None:
    np.set_printoptions(precision=6, suppress=True)

    network = NeuralNetwork(
        [
            Dense(3, 8, seed=42),
            Dense(8, 4, seed=43),
            Dense(
                4,
                1,
                activation=linear,
                activation_derivative=linear_derivative,
                seed=44,
            ),
        ]
    )

    inputs = np.array(
        [
            [0.6, 0.8, 0.4],
            [0.3, 0.9, 0.7],
            [0.9, 0.2, 0.5],
            [0.1, 0.4, 0.8],
            [0.7, 1.0, 0.3],
        ],
        dtype=np.float64,
    )

    print("========== FIRST NEURAL NETWORK ==========")

    print(f"Input shape: {inputs.shape}")
    print(f"Trainable parameters: {network.parameter_count}")

    output = network.forward(inputs)

    for index, layer in enumerate(network.layers, start=1):
        print(f"\nLAYER {index}")
        print(f"Weights shape: {layer.weights.shape}")
        print(f"Biases shape: {layer.biases.shape}")
        print(f"Output shape: {layer.output.shape}")
        print(f"Parameters: {layer.parameter_count}")
        print(f"Activations:\n{layer.output}")

    print("\nFINAL PREDICTIONS")
    print(output)

    print(f"\nOutput shape: {output.shape}")

    print("========== EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    main()
