import cv2
import numpy as np
from numpy.typing import NDArray


def validate_image(image: NDArray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array")

    if image.dtype != np.uint8:
        raise TypeError("Image must use uint8 values")

    if image.size == 0:
        raise ValueError("Image must not be empty")

    if image.ndim == 2:
        return

    if image.ndim == 3 and image.shape[2] == 3:
        return

    raise ValueError("Expected a grayscale or BGR image")


def grayscale(image: NDArray) -> NDArray[np.uint8]:
    validate_image(image)

    if image.ndim == 2:
        return image.copy()

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def normalize(image: NDArray) -> NDArray[np.float32]:
    validate_image(image)

    return image.astype(np.float32) / np.float32(255.0)


def resize(
    image: NDArray,
    width: int,
    height: int,
) -> NDArray[np.uint8]:
    validate_image(image)

    if type(width) is not int or type(height) is not int:
        raise TypeError("Dimensions must be integers")

    if width <= 0 or height <= 0:
        raise ValueError("Dimensions must be positive")

    shrinking = width <= image.shape[1] and height <= image.shape[0]

    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR

    return cv2.resize(
        image,
        (width, height),
        interpolation=interpolation,
    )
