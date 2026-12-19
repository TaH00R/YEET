from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from yeet.vision.digits import (
    DigitRecognition,
    DigitRecognizer,
)
from yeet.vision.score_recovery import recognize_joined
from yeet.vision.score_segmentation import (
    extract_final_score_region,
    score_mask,
    segment_digits,
)
from yeet.vision.state import GameState


@dataclass(frozen=True, slots=True)
class ScoreConfig:
    min_digits: int = 1
    max_digits: int = 9
    min_foreground_coverage: float = 0.90

    def __post_init__(self):
        if type(self.min_digits) is not int:
            raise ValueError("Invalid minimum digit count")

        if type(self.max_digits) is not int:
            raise ValueError("Invalid maximum digit count")

        if not 1 <= self.min_digits <= self.max_digits:
            raise ValueError("Invalid digit count limits")

        if not isfinite(self.min_foreground_coverage):
            raise ValueError("Invalid foreground coverage")

        if not 0 < self.min_foreground_coverage <= 1:
            raise ValueError("Invalid foreground coverage")


@dataclass(frozen=True, slots=True)
class ScoreRecognition:
    score: int | None
    text: str | None
    digits: tuple[DigitRecognition, ...]
    confidence: float
    foreground_coverage: float
    reason: str

    @property
    def valid(self) -> bool:
        return self.score is not None


class ScoreRecognizer:
    def __init__(
        self,
        digits: DigitRecognizer,
        config: ScoreConfig | None = None,
    ):
        if not digits.complete:
            raise ValueError(f"Incomplete digit bank: {digits.missing_digits}")

        self.digits = digits
        self.config = config or ScoreConfig()

    @classmethod
    def from_directory(
        cls,
        directory: Path,
        config: ScoreConfig | None = None,
    ):
        return cls(
            DigitRecognizer.from_directory(directory),
            config,
        )

    @staticmethod
    def rejected(
        reason: str,
        digits: tuple[DigitRecognition, ...] = (),
        coverage: float = 0.0,
    ) -> ScoreRecognition:
        return ScoreRecognition(
            score=None,
            text=None,
            digits=digits,
            confidence=0.0,
            foreground_coverage=coverage,
            reason=reason,
        )

    def recognize_mask(
        self,
        mask: NDArray[np.uint8],
    ) -> ScoreRecognition:
        glyphs = segment_digits(mask)

        if not glyphs:
            return self.rejected("no_digits")

        if len(glyphs) > self.config.max_digits:
            return self.rejected("invalid_digit_count")

        total = np.count_nonzero(mask)

        accounted = np.zeros_like(mask)

        for glyph in glyphs:
            x, y, w, h = glyph.bbox

            accounted[y : y + h, x : x + w] = mask[y : y + h, x : x + w]

        coverage = float(np.count_nonzero(accounted) / total)

        if coverage < self.config.min_foreground_coverage:
            return self.rejected(
                "unaccounted_foreground",
                coverage=coverage,
            )

        results = tuple(self.digits.recognize(glyph.image) for glyph in glyphs)

        if any(not result.valid for result in results):
            recovered = []

            for glyph, result in zip(glyphs, results, strict=True):
                split = (
                    recognize_joined(
                        mask,
                        glyph.bbox,
                        self.digits,
                    )
                    if not result.valid
                    else ()
                )

                recovered.extend(split or (result,))

            results = tuple(recovered)

        if not self.config.min_digits <= len(results) <= self.config.max_digits:
            return self.rejected(
                "invalid_digit_count",
                results,
                coverage,
            )

        if any(not result.valid for result in results):
            return self.rejected(
                "unrecognized_digit",
                results,
                coverage,
            )

        text = "".join(str(result.digit) for result in results)

        if len(text) > 1 and text.startswith("0"):
            return self.rejected(
                "leading_zero",
                results,
                coverage,
            )

        confidence = min(result.similarity for result in results)

        return ScoreRecognition(
            score=int(text),
            text=text,
            digits=results,
            confidence=confidence,
            foreground_coverage=coverage,
            reason="recognized",
        )

    def recognize(
        self,
        frame: NDArray[np.uint8],
        *,
        state: GameState,
        stabilized: bool,
    ) -> ScoreRecognition:
        if state is not GameState.VICTORY:
            return self.rejected("not_victory")

        if not stabilized:
            return self.rejected("not_stabilized")

        region = extract_final_score_region(frame)

        return self.recognize_mask(score_mask(region))
