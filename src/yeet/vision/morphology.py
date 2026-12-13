from enum import StrEnum
from numbers import Integral

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from yeet.vision.segmentation import validate_mask


class KernelShape(StrEnum):
    RECTANGLE = "rectangle"
    CROSS = "cross"
    ELLIPSE = "ellipse"


class MorphOperation(StrEnum):
    ERODE = "erode"
    DILATE = "dilate"
    OPEN = "open"
    CLOSE = "close"


def make_kernel(
    size: int = 3,
    shape: KernelShape = KernelShape.ELLIPSE,
) -> np.ndarray:
    if isinstance(size, bool) or not isinstance(size, Integral):
        raise TypeError("Kernel size must be an integer")

    if size < 1 or size % 2 == 0:
        raise ValueError("Kernel size must be positive and odd")

    shapes = {
        KernelShape.RECTANGLE: cv2.MORPH_RECT,
        KernelShape.CROSS: cv2.MORPH_CROSS,
        KernelShape.ELLIPSE: cv2.MORPH_ELLIPSE,
    }

    return cv2.getStructuringElement(
        shapes[KernelShape(shape)],
        (int(size), int(size)),
    )


def validate_kernel(kernel: np.ndarray) -> None:
    if not isinstance(kernel, np.ndarray):
        raise TypeError("Expected a NumPy array")

    if kernel.ndim != 2 or kernel.size == 0:
        raise ValueError("Expected a nonempty 2D kernel")

    if kernel.dtype != np.uint8:
        raise TypeError("Kernel must use uint8")

    height, width = kernel.shape

    if height % 2 == 0 or width % 2 == 0:
        raise ValueError("Kernel dimensions must be odd")

    if np.any((kernel != 0) & (kernel != 1)):
        raise ValueError("Kernel values must be 0 or 1")

    if not np.any(kernel):
        raise ValueError("Kernel cannot be empty")


def validate_iterations(iterations: int) -> None:
    if isinstance(iterations, bool) or not isinstance(iterations, Integral):
        raise TypeError("Iterations must be an integer")

    if iterations < 1:
        raise ValueError("Iterations must be positive")


def _morph_numpy(
    mask: np.ndarray,
    kernel: np.ndarray,
    erode: bool,
) -> np.ndarray:
    height, width = kernel.shape

    padded = np.pad(
        mask,
        (
            (height // 2, height // 2),
            (width // 2, width // 2),
        ),
        mode="constant",
        constant_values=0,
    )

    windows = sliding_window_view(
        padded,
        kernel.shape,
    )

    active = windows[..., kernel.astype(bool)]

    reduction = np.min if erode else np.max

    return reduction(active, axis=-1)


def morphology_numpy(
    mask: np.ndarray,
    kernel: np.ndarray,
    operation: MorphOperation,
    iterations: int = 1,
) -> np.ndarray:
    validate_mask(mask)
    validate_kernel(kernel)
    validate_iterations(iterations)

    operation = MorphOperation(operation)

    sequences = {
        MorphOperation.ERODE: (True,),
        MorphOperation.DILATE: (False,),
        MorphOperation.OPEN: (True, False),
        MorphOperation.CLOSE: (False, True),
    }

    result = mask.copy()

    for erode in sequences[operation]:
        for _ in range(iterations):
            result = _morph_numpy(
                result,
                kernel,
                erode,
            )

    return result


def morphology(
    mask: np.ndarray,
    kernel: np.ndarray,
    operation: MorphOperation,
    iterations: int = 1,
) -> np.ndarray:
    validate_mask(mask)
    validate_kernel(kernel)
    validate_iterations(iterations)

    operations = {
        MorphOperation.ERODE: cv2.MORPH_ERODE,
        MorphOperation.DILATE: cv2.MORPH_DILATE,
        MorphOperation.OPEN: cv2.MORPH_OPEN,
        MorphOperation.CLOSE: cv2.MORPH_CLOSE,
    }

    return cv2.morphologyEx(
        mask,
        operations[MorphOperation(operation)],
        kernel,
        iterations=int(iterations),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def clean_mask(
    mask: np.ndarray,
    opening_size: int = 3,
    closing_size: int = 3,
    shape: KernelShape = KernelShape.ELLIPSE,
) -> np.ndarray:
    opening_kernel = make_kernel(
        opening_size,
        shape,
    )

    closing_kernel = make_kernel(
        closing_size,
        shape,
    )

    opened = morphology(
        mask,
        opening_kernel,
        MorphOperation.OPEN,
    )

    return morphology(
        opened,
        closing_kernel,
        MorphOperation.CLOSE,
    )
