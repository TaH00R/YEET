import cv2
import numpy as np

from yeet.vision.segmentation import validate_mask


def contour_points(contour: np.ndarray) -> np.ndarray:
    if not isinstance(contour, np.ndarray):
        raise TypeError("Expected a NumPy array")

    if contour.ndim == 3 and contour.shape[1:] == (1, 2):
        contour = contour[:, 0, :]

    if contour.ndim != 2 or contour.shape[1] != 2:
        raise ValueError("Expected contour points with shape (N, 2)")

    if contour.shape[0] == 0:
        raise ValueError("Contour cannot be empty")

    if not np.issubdtype(contour.dtype, np.number):
        raise TypeError("Contour coordinates must be numeric")

    if np.iscomplexobj(contour):
        raise TypeError("Contour coordinates must be real")

    if not np.all(np.isfinite(contour)):
        raise ValueError("Contour coordinates must be finite")

    return contour.astype(np.float64, copy=False)


def find_contours(mask: np.ndarray) -> tuple[np.ndarray, ...]:
    validate_mask(mask)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    return tuple(contours)


def contour_perimeter(
    contour: np.ndarray,
    closed: bool = True,
) -> float:
    points = contour_points(contour)

    if closed:
        differences = np.roll(points, -1, axis=0) - points
    else:
        differences = np.diff(points, axis=0)

    distances = np.linalg.norm(differences, axis=1)

    return float(np.sum(distances))


def polygon_area(contour: np.ndarray) -> float:
    points = contour_points(contour)

    if len(points) < 3:
        return 0.0

    points = points - points[0]

    x = points[:, 0]
    y = points[:, 1]

    area = np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))

    return float(abs(area) * 0.5)


def convex_hull(contour: np.ndarray) -> np.ndarray:
    points = contour_points(contour)

    return cv2.convexHull(points.astype(np.float32))


def largest_contour(mask: np.ndarray) -> np.ndarray | None:
    contours = find_contours(mask)

    if not contours:
        return None

    return max(contours, key=polygon_area)
