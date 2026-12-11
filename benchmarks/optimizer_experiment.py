import time

import numpy as np

from yeet.ml.activations import linear, linear_derivative
from yeet.ml.layers import Dense
from yeet.ml.losses import mse, mse_derivative
from yeet.ml.network import NeuralNetwork
from yeet.ml.optimizers import Adam


def create_network() -> NeuralNetwork:
    return NeuralNetwork(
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


def main() -> None:
    rng = np.random.default_rng(42)

    inputs = rng.uniform(-1.0, 1.0, size=(512, 1))
    targets = np.sin(np.pi * inputs)

    test_inputs = np.linspace(
        -1.0,
        1.0,
        256,
    ).reshape(-1, 1)

    test_targets = np.sin(np.pi * test_inputs)

    epochs = 3000

    results = {}

    print("========== OPTIMIZER COMPARISON ==========")

    for name in ("Gradient Descent", "Adam"):
        network = create_network()

        optimizer = Adam(network, learning_rate=0.001) if name == "Adam" else None

        initial_loss = mse(
            network.forward(inputs),
            targets,
        )

        print(f"\nOPTIMIZER: {name}")
        print(f"Parameters: {network.parameter_count}")
        print(f"Initial loss: {initial_loss:.10f}")

        start = time.perf_counter()

        for epoch in range(1, epochs + 1):
            predictions = network.forward(inputs)

            gradient = mse_derivative(
                predictions,
                targets,
            )

            network.backward(gradient)

            if optimizer is None:
                network.step(learning_rate=0.005)
            else:
                optimizer.step()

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
                    f"Epoch {epoch:04d} | "
                    f"Train: {train_loss:.10f} | "
                    f"Test: {test_loss:.10f}",
                    flush=True,
                )

        elapsed = time.perf_counter() - start

        predictions = network.forward(test_inputs)

        error = predictions - test_targets

        results[name] = {
            "mse": mse(predictions, test_targets),
            "mae": float(np.mean(np.abs(error))),
            "max_error": float(np.max(np.abs(error))),
            "time": elapsed,
        }

    print("\nFINAL COMPARISON")

    for name, result in results.items():
        print(f"\n{name}")
        print(f"MSE: {result['mse']:.10f}")
        print(f"MAE: {result['mae']:.10f}")
        print(f"Maximum error: {result['max_error']:.10f}")
        print(f"Training time: {result['time']:.3f}s")

    gd = results["Gradient Descent"]["mse"]
    adam = results["Adam"]["mse"]

    if adam > 0:
        print(f"\nGD/Adam MSE ratio: {gd / adam:.3f}x")

    print("========== EXPERIMENT COMPLETE ==========")


if __name__ == "__main__":
    main()
