import numpy as np
import pytest

from yeet.ml.activations import (
    linear,
    linear_derivative,
    tanh,
    tanh_derivative,
)
from yeet.ml.gradient_check import check_gradients
from yeet.ml.layers import Dense
from yeet.ml.losses import mse, mse_derivative
from yeet.ml.network import NeuralNetwork
from yeet.ml.optimizers import Adam


def make_linear_network():
    return NeuralNetwork(
        [
            Dense(
                1,
                1,
                activation=linear,
                activation_derivative=linear_derivative,
                seed=42,
            )
        ]
    )


def test_dense_forward():
    layer = Dense(
        2,
        1,
        activation=linear,
        activation_derivative=linear_derivative,
        seed=42,
    )

    layer.weights[:] = [[2.0], [3.0]]
    layer.biases[:] = [1.0]

    inputs = np.array([[1.0, 2.0], [3.0, 4.0]])

    np.testing.assert_allclose(
        layer.forward(inputs),
        [[9.0], [19.0]],
    )


def test_parameter_count():
    network = NeuralNetwork(
        [
            Dense(1, 32),
            Dense(32, 32),
            Dense(32, 1),
        ]
    )

    assert network.parameter_count == 1153


def test_incompatible_layers():
    with pytest.raises(ValueError):
        NeuralNetwork(
            [
                Dense(2, 4),
                Dense(3, 1),
            ]
        )


def test_backward_requires_forward():
    layer = Dense(2, 1)

    with pytest.raises(RuntimeError):
        layer.backward(np.ones((1, 1)))


def test_mse():
    predictions = np.array([1.0, 2.0, 3.0])
    targets = np.array([2.0, 4.0, 6.0])

    assert mse(predictions, targets) == pytest.approx(14 / 3)


def test_mse_derivative():
    predictions = np.array([1.0, 2.0])
    targets = np.array([2.0, 4.0])

    np.testing.assert_allclose(
        mse_derivative(predictions, targets),
        [-1.0, -2.0],
    )


def test_backpropagation():
    network = NeuralNetwork(
        [
            Dense(
                2,
                4,
                activation=tanh,
                activation_derivative=tanh_derivative,
                seed=42,
            ),
            Dense(
                4,
                1,
                activation=linear,
                activation_derivative=linear_derivative,
                seed=43,
            ),
        ]
    )

    inputs = np.array(
        [
            [0.2, 0.5],
            [-0.4, 0.8],
            [0.7, -0.3],
        ]
    )

    targets = np.array([[0.5], [0.2], [0.8]])

    result = check_gradients(network, inputs, targets)

    assert result.passed
    assert result.failed_parameters == 0
    assert result.parameters_checked == network.parameter_count


def test_gradient_descent_learning():
    network = make_linear_network()

    inputs = np.linspace(-1, 1, 100).reshape(-1, 1)
    targets = 3 * inputs + 2

    for _ in range(500):
        network.train_step(inputs, targets, 0.1)

    predictions = network.forward(inputs)

    assert mse(predictions, targets) < 1e-8

    np.testing.assert_allclose(
        network.layers[0].weights,
        [[3.0]],
        atol=1e-4,
    )

    np.testing.assert_allclose(
        network.layers[0].biases,
        [2.0],
        atol=1e-4,
    )


def test_adam_learning():
    network = make_linear_network()

    optimizer = Adam(network, learning_rate=0.05)

    inputs = np.linspace(-1, 1, 100).reshape(-1, 1)
    targets = 3 * inputs + 2

    for _ in range(500):
        predictions = network.forward(inputs)

        network.backward(mse_derivative(predictions, targets))

        optimizer.step()

    assert mse(network.forward(inputs), targets) < 1e-8


def test_adam_requires_backward():
    network = make_linear_network()
    optimizer = Adam(network)

    with pytest.raises(RuntimeError):
        optimizer.step()
