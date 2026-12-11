from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from yeet.control.coordinates import Point
from yeet.vision.preprocessing import grayscale


class GameState(Enum):
    UNKNOWN = "unknown"
    PAUSED = "paused"
    PLAYING = "playing"


@dataclass(frozen=True, slots=True)
class TemplateMatch:
    confidence: float
    center: Point


@dataclass(frozen=True, slots=True)
class StateDetection:
    state: GameState
    resume: TemplateMatch
    pause: TemplateMatch


class GameStateDetector:
    def __init__(
        self,
        directory: Path = Path("data/templates"),
        threshold: float = 0.85,
        margin: float = 0.10,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("Invalid confidence threshold")

        if not 0 <= margin <= 1:
            raise ValueError("Invalid confidence margin")

        self.threshold = threshold
        self.margin = margin

        self.resume_template = self._load(directory / "resume.png")

        self.pause_template = self._load(directory / "pause.png")

    @staticmethod
    def _load(path: Path) -> NDArray[np.uint8]:
        template = cv2.imread(
            str(path),
            cv2.IMREAD_GRAYSCALE,
        )

        if template is None:
            raise RuntimeError(f"Unable to load {path}")

        if float(template.std()) < 1.0:
            raise ValueError(f"Template has insufficient contrast: {path}")

        return template

    @staticmethod
    def _match(
        image: NDArray[np.uint8],
        template: NDArray[np.uint8],
    ) -> TemplateMatch:
        height, width = template.shape

        if height > image.shape[0] or width > image.shape[1]:
            raise ValueError("Template exceeds search region")

        result = cv2.matchTemplate(
            image,
            template,
            cv2.TM_CCOEFF_NORMED,
        )

        _, confidence, _, location = cv2.minMaxLoc(result)

        return TemplateMatch(
            confidence=float(confidence),
            center=Point(
                location[0] + width / 2,
                location[1] + height / 2,
            ),
        )

    def detect(self, frame: NDArray) -> StateDetection:
        height, width = frame.shape[:2]

        region = grayscale(frame[: int(height * 0.15), : int(width * 0.15)])

        resume = self._match(
            region,
            self.resume_template,
        )

        pause = self._match(
            region,
            self.pause_template,
        )

        state = GameState.UNKNOWN

        if (
            resume.confidence >= self.threshold
            and resume.confidence - pause.confidence >= self.margin
        ):
            state = GameState.PAUSED

        elif (
            pause.confidence >= self.threshold
            and pause.confidence - resume.confidence >= self.margin
        ):
            state = GameState.PLAYING

        return StateDetection(
            state=state,
            resume=resume,
            pause=pause,
        )
