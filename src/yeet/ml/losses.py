import numpy as np
from numpy.typing import NDArray


def validate_predictions(
    predictions: NDArray,
    targets: NDArray,
) -> tuple[NDArray, NDArray]:
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target shapes must match")

    if predictions.size == 0:
        raise ValueError("Predictions must not be empty")

    if not np.isfinite(predictions).all():
        raise ValueError("Predictions must be finite")

    if not np.isfinite(targets).all():
        raise ValueError("Targets must be finite")

    return predictions, targets


def mse(
    predictions: NDArray,
    targets: NDArray,
) -> float:
    predictions, targets = validate_predictions(
        predictions,
        targets,
    )

    return float(np.mean((predictions - targets) ** 2))


def mse_derivative(
    predictions: NDArray,
    targets: NDArray,
) -> NDArray:
    predictions, targets = validate_predictions(
        predictions,
        targets,
    )

    return 2.0 * (predictions - targets) / predictions.size
