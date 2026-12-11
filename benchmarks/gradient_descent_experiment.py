import numpy as np

from yeet.ml.losses import mse, mse_derivative


def main() -> None:
    inputs = np.linspace(-1.0, 1.0, 200)
    targets = 3.0 * inputs + 2.0

    weight = 0.0
    bias = 0.0

    learning_rate = 0.1
    epochs = 200

    print("========== GRADIENT DESCENT ==========")

    for epoch in range(epochs + 1):
        predictions = weight * inputs + bias
        loss = mse(predictions, targets)

        if epoch % 20 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:03d} | "
                f"Loss: {loss:.10f} | "
                f"Weight: {weight:.6f} | "
                f"Bias: {bias:.6f}"
            )

        if epoch == epochs:
            break

        output_gradient = mse_derivative(
            predictions,
            targets,
        )

        weight_gradient = float(np.sum(output_gradient * inputs))

        bias_gradient = float(np.sum(output_gradient))

        weight -= learning_rate * weight_gradient
        bias -= learning_rate * bias_gradient

    print("\nLEARNED PARAMETERS")
    print(f"Weight: {weight:.8f}")
    print(f"Bias: {bias:.8f}")

    test_inputs = np.array([-0.8, 0.25, 1.5, 2.0])

    print("\nPREDICTIONS")

    for x in test_inputs:
        prediction = weight * x + bias
        expected = 3.0 * x + 2.0

        print(
            f"Input: {x:6.2f} | "
            f"Predicted: {prediction:9.6f} | "
            f"Expected: {expected:9.6f}"
        )

    print("\n========== TRAINING COMPLETE ==========")


if __name__ == "__main__":
    main()
