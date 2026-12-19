from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from yeet.vision.result_stability import crop_region
from yeet.vision.ui_matching import (
    match_ui_template,
    reference_size,
)


class ResultCompletionDetector:
    def __init__(
        self,
        template_path: Path = Path("data/templates/result_best.png"),
        threshold: float = 0.85,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("Invalid completion threshold")

        template = cv2.imread(
            str(template_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if template is None:
            raise RuntimeError(f"Cannot read {template_path}")

        if float(template.std()) < 1:
            raise ValueError("Insufficient template contrast")

        self.template = template
        self.reference_size = reference_size(template_path.parent)
        self.threshold = threshold

    def confidence(
        self,
        frame: NDArray[np.uint8],
    ) -> float:
        region = crop_region(
            frame,
            (0.35, 0.60, 0.65, 0.68),
        )

        gray = cv2.cvtColor(
            region,
            cv2.COLOR_BGR2GRAY,
        )

        match = match_ui_template(
            gray,
            self.template,
            frame.shape,
            self.reference_size,
        )

        return match[0] if match is not None else 0.0

    def detected(
        self,
        frame: NDArray[np.uint8],
    ) -> bool:
        return self.confidence(frame) >= self.threshold
