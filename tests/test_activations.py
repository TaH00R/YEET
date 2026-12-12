import numpy as np
import pytest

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


def test_relu():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    np.testing.assert_array_equal(
        relu(x),
        [0.0, 0.0, 0.0, 1.0, 2.0],
    )


def test_relu_derivative():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])

    np.testing.assert_array_equal(
        relu_derivative(x),
        [0.0, 0.0, 0.0, 1.0, 1.0],
    )


def test_sigmoid():
    x = np.array([-1.0, 0.0, 1.0])

    np.testing.assert_allclose(
        sigmoid(x),
        [0.2689414214, 0.5, 0.7310585786],
    )


def test_sigmoid_numerical_stability():
    x = np.array([-1000.0, 0.0, 1000.0])

    with np.errstate(over="raise", invalid="raise"):
        result = sigmoid(x)

    np.testing.assert_allclose(result, [0.0, 0.5, 1.0])


def test_tanh():
    x = np.array([-1.0, 0.0, 1.0])

    np.testing.assert_allclose(
        tanh(x),
        [-0.7615941559, 0.0, 0.7615941559],
    )


def test_linear():
    x = np.array([-10.0, 0.0, 10.0])

    np.testing.assert_array_equal(linear(x), x)


@pytest.mark.parametrize(
    "activation,derivative",
    [
        (relu, relu_derivative),
        (sigmoid, sigmoid_derivative),
        (tanh, tanh_derivative),
        (linear, linear_derivative),
    ],
)
def test_activation_numerical_derivative(
    activation,
    derivative,
):
    x = np.array([-2.0, -0.5, 0.5, 2.0])
    epsilon = 1e-5

    numerical = (activation(x + epsilon) - activation(x - epsilon)) / (2 * epsilon)

    analytical = derivative(x)

    np.testing.assert_allclose(
        numerical,
        analytical,
        rtol=1e-5,
        atol=1e-7,
    )
