from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from yeet.vision.glyph_similarity import aligned_similarity


@dataclass(frozen=True, slots=True)
class DigitConfig:
    min_similarity: float = 0.74
    min_margin: float = 0.10
    max_shift: int = 1

    def __post_init__(self):
        if not isfinite(self.min_similarity):
            raise ValueError("Invalid similarity")

        if not 0 < self.min_similarity <= 1:
            raise ValueError("Invalid similarity")

        if not isfinite(self.min_margin):
            raise ValueError("Invalid margin")

        if not 0 <= self.min_margin <= 1:
            raise ValueError("Invalid margin")

        if type(self.max_shift) is not int or self.max_shift < 0:
            raise ValueError("Invalid maximum shift")


@dataclass(frozen=True, slots=True)
class DigitRecognition:
    digit: int | None
    similarity: float
    margin: float
    candidate: int | None
    reason: str

    @property
    def valid(self):
        return self.digit is not None


class DigitRecognizer:
    def __init__(
        self,
        templates,
        config: DigitConfig | None = None,
    ):
        self.config = config or DigitConfig()

        self.templates = {}

        for digit, images in templates.items():
            if type(digit) is not int or not 0 <= digit <= 9:
                raise ValueError("Invalid template label")

            validated = []

            for image in images:
                if (
                    image.shape != (36, 24)
                    or image.dtype != np.uint8
                    or not image.any()
                ):
                    raise ValueError("Invalid digit template")

                copied = image.copy()
                copied.flags.writeable = False

                validated.append(copied)

            if validated:
                self.templates[digit] = tuple(validated)

        if len(self.templates) < 2:
            raise ValueError("Insufficient digit classes")

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        config: DigitConfig | None = None,
    ):
        templates = defaultdict(list)

        for digit in range(10):
            folder = directory / str(digit)

            if not folder.exists():
                continue

            for path in sorted(folder.glob("*.png")):
                image = cv2.imread(
                    str(path),
                    cv2.IMREAD_GRAYSCALE,
                )

                if image is None:
                    raise RuntimeError(f"Cannot read {path}")

                templates[digit].append(image)

        return cls(templates, config)

    @property
    def missing_digits(self):
        return tuple(digit for digit in range(10) if digit not in self.templates)

    @property
    def complete(self):
        return not self.missing_digits

    def recognize(
        self,
        glyph: NDArray[np.uint8],
    ) -> DigitRecognition:
        if glyph.shape != (36, 24) or glyph.dtype != np.uint8:
            raise ValueError("Invalid glyph")

        if not glyph.any():
            return DigitRecognition(
                None,
                0.0,
                0.0,
                None,
                "empty_glyph",
            )

        scores = []

        for digit, templates in self.templates.items():
            similarity = max(
                aligned_similarity(
                    glyph,
                    template,
                    self.config.max_shift,
                )
                for template in templates
            )

            scores.append((digit, similarity))

        scores.sort(key=lambda item: (-item[1], item[0]))

        candidate, best = scores[0]
        margin = best - scores[1][1]

        if best < self.config.min_similarity:
            return DigitRecognition(
                None,
                best,
                margin,
                candidate,
                "low_similarity",
            )

        if margin < self.config.min_margin:
            return DigitRecognition(
                None,
                best,
                margin,
                candidate,
                "ambiguous",
            )

        return DigitRecognition(
            candidate,
            best,
            margin,
            candidate,
            "recognized",
        )
