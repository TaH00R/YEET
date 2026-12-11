import time

import numpy as np

from yeet.ml.activations import linear, linear_derivative
from yeet.ml.layers import Dense
from yeet.ml.losses import mse
from yeet.ml.network import NeuralNetwork


def main() -> None:
    rng = np.random.default_rng(42)

    inputs = rng.uniform(
        -1.0,
        1.0,
        size=(512, 1),
    )

    targets = np.sin(np.pi * inputs)

    test_inputs = np.linspace(
        -1.0,
        1.0,
        256,
    ).reshape(-1, 1)

    test_targets = np.sin(np.pi * test_inputs)

    network = NeuralNetwork(
        [
            Dense(1, 32, seed=42),
            Dense(32, 32, seed=43),
            Dense(
                32,
                1,
                activation=linear,
                activation_derivative=linear_derivative,
                seed=44,
            ),
        ]
    )

    epochs = 3000
    learning_rate = 0.005

    print("========== NEURAL NETWORK TRAINING ==========")
    print("Target function: sin(pi * x)")
    print(f"Training samples: {len(inputs)}")
    print(f"Evaluation samples: {len(test_inputs)}")
    print(f"Parameters: {network.parameter_count}")
    print(f"Learning rate: {learning_rate}")

    initial_loss = mse(
        network.forward(inputs),
        targets,
    )

    print(f"Initial loss: {initial_loss:.8f}")

    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        network.train_step(
            inputs,
            targets,
            learning_rate,
        )

        if epoch == 1 or epoch % 300 == 0:
            train_loss = mse(
                network.forward(inputs),
                targets,
            )

            test_loss = mse(
                network.forward(test_inputs),
                test_targets,
            )

            print(
                f"Epoch {epoch:04d} | Train: {train_loss:.8f} | Test: {test_loss:.8f}",
                flush=True,
            )

    elapsed = time.perf_counter() - start

    predictions = network.forward(test_inputs)

    final_loss = mse(predictions, test_targets)

    mae = float(np.mean(np.abs(predictions - test_targets)))

    maximum_error = float(np.max(np.abs(predictions - test_targets)))

    print("\nFINAL RESULTS")
    print(f"Training time: {elapsed:.3f} seconds")
    print(f"Evaluation MSE: {final_loss:.8f}")
    print(f"Evaluation MAE: {mae:.8f}")
    print(f"Maximum error: {maximum_error:.8f}")

    samples = np.array([-1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0]).reshape(
        -1, 1
    )

    predicted = network.forward(samples)

    print("\nPREDICTIONS")

    for x, prediction in zip(
        samples.ravel(),
        predicted.ravel(),
        strict=True,
    ):
        expected = np.sin(np.pi * x)

        print(
            f"Input: {x:6.2f} | "
            f"Predicted: {prediction:9.6f} | "
            f"Expected: {expected:9.6f}"
        )

    print("\n========== TRAINING COMPLETE ==========")


if __name__ == "__main__":
    main()
