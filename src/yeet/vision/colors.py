import cv2
import numpy as np

from yeet.vision.preprocessing import validate_image


def validate_color_image(image: np.ndarray) -> None:
    validate_image(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel color image")


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    validate_color_image(image)

    return image[..., ::-1].copy()


def rgb_to_bgr(image: np.ndarray) -> np.ndarray:
    validate_color_image(image)

    return image[..., ::-1].copy()


def rgb_to_hsv(image: np.ndarray) -> np.ndarray:
    validate_color_image(image)

    rgb = image.astype(np.float32) / np.float32(255.0)

    r, g, b = np.moveaxis(rgb, -1, 0)

    maximum = np.max(rgb, axis=-1)
    minimum = np.min(rgb, axis=-1)
    delta = maximum - minimum

    hue = np.zeros_like(maximum)
    saturation = np.zeros_like(maximum)

    nonzero_delta = delta > 0

    red = nonzero_delta & (maximum == r)
    green = nonzero_delta & ~red & (maximum == g)
    blue = nonzero_delta & ~red & ~green

    hue[red] = ((g[red] - b[red]) / delta[red]) % 6.0

    hue[green] = ((b[green] - r[green]) / delta[green]) + 2.0

    hue[blue] = ((r[blue] - g[blue]) / delta[blue]) + 4.0

    hue *= 60.0

    hue %= 360.0

    np.divide(
        delta,
        maximum,
        out=saturation,
        where=maximum > 0,
    )

    return np.stack(
        (hue, saturation, maximum),
        axis=-1,
    )


def bgr_to_hsv(image: np.ndarray) -> np.ndarray:
    return rgb_to_hsv(bgr_to_rgb(image))


def hsv_to_opencv(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("Expected a NumPy array")

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a three-channel HSV image")

    if image.size == 0:
        raise ValueError("HSV image cannot be empty")

    if not np.issubdtype(image.dtype, np.floating):
        raise TypeError("Expected floating-point HSV values")

    if not np.all(np.isfinite(image)):
        raise ValueError("HSV values must be finite")

    hue, saturation, value = np.moveaxis(image, -1, 0)

    if np.any((hue < 0) | (hue >= 360)):
        raise ValueError("Hue must be in [0, 360)")

    if np.any((saturation < 0) | (saturation > 1)):
        raise ValueError("Saturation must be in [0, 1]")

    if np.any((value < 0) | (value > 1)):
        raise ValueError("Value must be in [0, 1]")

    result = np.empty(image.shape, dtype=np.uint8)

    result[..., 0] = np.rint(hue / 2.0) % 180
    result[..., 1] = np.rint(saturation * 255.0)
    result[..., 2] = np.rint(value * 255.0)

    return result


def bgr_to_hsv_opencv(image: np.ndarray) -> np.ndarray:
    validate_color_image(image)

    return cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
