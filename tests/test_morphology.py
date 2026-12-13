import numpy as np
import pytest

from yeet.vision.morphology import (
    KernelShape,
    MorphOperation,
    clean_mask,
    make_kernel,
    morphology,
    morphology_numpy,
    validate_kernel,
)


@pytest.fixture
def square_mask():
    mask = np.zeros((15, 15), dtype=np.uint8)
    mask[5:10, 5:10] = 255

    return mask


@pytest.mark.parametrize(
    "implementation",
    [morphology, morphology_numpy],
)
def test_erosion(square_mask, implementation):
    kernel = make_kernel(3, KernelShape.RECTANGLE)

    result = implementation(
        square_mask,
        kernel,
        MorphOperation.ERODE,
    )

    expected = np.zeros_like(square_mask)
    expected[6:9, 6:9] = 255

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "implementation",
    [morphology, morphology_numpy],
)
def test_dilation(square_mask, implementation):
    kernel = make_kernel(3, KernelShape.RECTANGLE)

    result = implementation(
        square_mask,
        kernel,
        MorphOperation.DILATE,
    )

    expected = np.zeros_like(square_mask)
    expected[4:11, 4:11] = 255

    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    "implementation",
    [morphology, morphology_numpy],
)
def test_opening_removes_noise(
    square_mask,
    implementation,
):
    noisy = square_mask.copy()

    noisy[1, 1] = 255
    noisy[13, 13] = 255

    result = implementation(
        noisy,
        make_kernel(3, KernelShape.RECTANGLE),
        MorphOperation.OPEN,
    )

    np.testing.assert_array_equal(
        result,
        square_mask,
    )


@pytest.mark.parametrize(
    "implementation",
    [morphology, morphology_numpy],
)
def test_closing_fills_hole(
    square_mask,
    implementation,
):
    damaged = square_mask.copy()
    damaged[7, 7] = 0

    result = implementation(
        damaged,
        make_kernel(3, KernelShape.RECTANGLE),
        MorphOperation.CLOSE,
    )

    np.testing.assert_array_equal(
        result,
        square_mask,
    )


@pytest.mark.parametrize("operation", list(MorphOperation))
@pytest.mark.parametrize("shape", list(KernelShape))
@pytest.mark.parametrize("size", [3, 5])
@pytest.mark.parametrize("iterations", [1, 2])
def test_against_opencv(
    operation,
    shape,
    size,
    iterations,
):
    rng = np.random.default_rng(42)

    mask = (rng.random((64, 64)) > 0.4).astype(np.uint8) * 255

    kernel = make_kernel(size, shape)

    expected = morphology(
        mask,
        kernel,
        operation,
        iterations,
    )

    actual = morphology_numpy(
        mask,
        kernel,
        operation,
        iterations,
    )

    np.testing.assert_array_equal(
        actual,
        expected,
    )


@pytest.mark.parametrize("shape", list(KernelShape))
def test_kernel_properties(shape):
    kernel = make_kernel(5, shape)

    assert kernel.shape == (5, 5)
    assert kernel.dtype == np.uint8
    assert kernel[2, 2] == 1

    np.testing.assert_array_equal(
        kernel,
        kernel[::-1, ::-1],
    )


@pytest.mark.parametrize("size", [0, -1, 2, 4])
def test_invalid_kernel_size(size):
    with pytest.raises(ValueError):
        make_kernel(size)


@pytest.mark.parametrize("size", [1.5, True, None])
def test_invalid_kernel_size_type(size):
    with pytest.raises(TypeError):
        make_kernel(size)


@pytest.mark.parametrize(
    "kernel",
    [
        np.zeros((3, 3), dtype=np.uint8),
        np.full((3, 3), 2, dtype=np.uint8),
        np.ones((2, 2), dtype=np.uint8),
        np.empty((0, 0), dtype=np.uint8),
    ],
)
def test_invalid_kernel(kernel):
    with pytest.raises(ValueError):
        validate_kernel(kernel)


@pytest.mark.parametrize(
    "implementation",
    [morphology, morphology_numpy],
)
@pytest.mark.parametrize("iterations", [0, -1])
def test_invalid_iterations(
    square_mask,
    implementation,
    iterations,
):
    with pytest.raises(ValueError):
        implementation(
            square_mask,
            make_kernel(),
            MorphOperation.OPEN,
            iterations,
        )


def test_input_is_not_modified(square_mask):
    original = square_mask.copy()

    result = morphology(
        square_mask,
        make_kernel(),
        MorphOperation.ERODE,
    )

    np.testing.assert_array_equal(
        square_mask,
        original,
    )

    assert not np.shares_memory(
        square_mask,
        result,
    )


def test_clean_mask(square_mask):
    noisy = square_mask.copy()

    noisy[1, 1] = 255
    noisy[7, 7] = 0

    result = clean_mask(
        noisy,
        opening_size=1,
        closing_size=3,
        shape=KernelShape.RECTANGLE,
    )

    assert result[7, 7] == 255

    result = clean_mask(
        square_mask,
        opening_size=3,
        closing_size=3,
        shape=KernelShape.RECTANGLE,
    )

    np.testing.assert_array_equal(
        result,
        square_mask,
    )
