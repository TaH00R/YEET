from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from yeet.control.coordinates import Point
from yeet.vision.preprocessing import grayscale
from yeet.vision.ui_matching import (
    match_ui_template,
    reference_size,
)


class GameState(Enum):
    UNKNOWN = "unknown"
    PAUSED = "paused"
    PLAYING = "playing"
    TRANSITION = "transition"
    VICTORY = "victory"
    DEFEAT = "defeat"

    @property
    def terminal(self) -> bool:
        return self in (
            GameState.VICTORY,
            GameState.DEFEAT,
        )

    @property
    def allows_shot(self) -> bool:
        return self is GameState.PLAYING


@dataclass(frozen=True, slots=True)
class TemplateMatch:
    confidence: float
    center: Point


@dataclass(frozen=True, slots=True)
class StateDetection:
    state: GameState
    resume: TemplateMatch
    pause: TemplateMatch
    victory: TemplateMatch | None = None
    defeat: TemplateMatch | None = None
    transition: TemplateMatch | None = None


class GameStateDetector:
    def __init__(
        self,
        directory: Path = Path("data/templates"),
        threshold: float = 0.85,
        margin: float = 0.10,
        terminal_threshold: float = 0.85,
        transition_threshold: float = 0.85,
    ) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("Invalid confidence threshold")

        if not 0 <= margin <= 1:
            raise ValueError("Invalid confidence margin")

        if not 0 < terminal_threshold <= 1:
            raise ValueError("Invalid terminal threshold")

        if not 0 < transition_threshold <= 1:
            raise ValueError("Invalid transition threshold")

        self.threshold = threshold
        self.reference_size = reference_size(directory)
        self.margin = margin
        self.terminal_threshold = terminal_threshold
        self.transition_threshold = transition_threshold

        self.resume_template = self._load(directory / "resume.png")

        self.pause_template = self._load(directory / "pause.png")

        self.victory_template = self._load_optional(directory / "victory.png")

        self.defeat_template = self._load_optional(directory / "defeat.png")

        self.transition_template = self._load_optional(directory / "transition.png")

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

    @classmethod
    def _load_optional(
        cls,
        path: Path,
    ) -> NDArray[np.uint8] | None:
        if not path.exists():
            return None

        return cls._load(path)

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

    def _match_region(
        self,
        image: NDArray[np.uint8],
        template: NDArray[np.uint8] | None,
        region: tuple[float, float, float, float],
    ) -> TemplateMatch | None:
        if template is None:
            return None

        height, width = image.shape[:2]

        x0, y0, x1, y1 = region

        left = round(x0 * width)
        top = round(y0 * height)
        right = round(x1 * width)
        bottom = round(y1 * height)

        cropped = image[top:bottom, left:right]

        match = match_ui_template(
            cropped,
            template,
            image.shape,
            self.reference_size,
        )

        if match is None:
            return None

        confidence, location, (w, h) = match

        return TemplateMatch(
            confidence=confidence,
            center=Point(
                left + location[0] + w / 2,
                top + location[1] + h / 2,
            ),
        )

    @staticmethod
    def _confidence(
        match: TemplateMatch | None,
    ) -> float:
        if match is None:
            return 0.0

        return match.confidence

    def detect(self, frame: NDArray) -> StateDetection:
        height, width = frame.shape[:2]

        image = grayscale(frame)

        region = image[
            : int(height * 0.15),
            : int(width * 0.15),
        ]

        resume = self._match(
            region,
            self.resume_template,
        )

        pause = self._match(
            region,
            self.pause_template,
        )

        victory = self._match_region(
            image,
            self.victory_template,
            (0.33, 0.08, 0.67, 0.32),
        )

        defeat = self._match_region(
            image,
            self.defeat_template,
            (0.33, 0.08, 0.67, 0.36),
        )

        transition = self._match_region(
            image,
            self.transition_template,
            (0.84, 0.78, 1.0, 1.0),
        )

        victory_score = self._confidence(victory)
        defeat_score = self._confidence(defeat)
        transition_score = self._confidence(transition)

        state = GameState.UNKNOWN

        if (
            victory_score >= self.terminal_threshold
            or defeat_score >= self.terminal_threshold
        ):
            if victory_score - defeat_score >= self.margin:
                state = GameState.VICTORY

            elif defeat_score - victory_score >= self.margin:
                state = GameState.DEFEAT

        elif (
            resume.confidence >= self.threshold
            and resume.confidence - pause.confidence >= self.margin
        ):
            state = GameState.PAUSED

        elif transition_score >= self.transition_threshold:
            state = GameState.TRANSITION

        elif (
            pause.confidence >= self.threshold
            and pause.confidence - resume.confidence >= self.margin
        ):
            state = GameState.PLAYING

        return StateDetection(
            state=state,
            resume=resume,
            pause=pause,
            victory=victory,
            defeat=defeat,
            transition=transition,
        )
