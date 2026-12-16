from dataclasses import dataclass
from enum import Enum

import numpy as np
from numpy.typing import NDArray

from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.score import ScoreRecognition, ScoreRecognizer
from yeet.vision.stars import StarRecognition, StarRecognizer
from yeet.vision.state import GameState, GameStateDetector


class OutcomeAction(Enum):
    CONTINUE = "continue"
    RESUME = "resume"
    WAIT = "wait"
    REOBSERVE = "reobserve"
    RETRY = "retry"
    ADVANCE = "advance"


@dataclass(frozen=True, slots=True)
class LevelResult:
    state: GameState
    action: OutcomeAction
    complete: bool
    stars: int | None = None
    score: int | None = None
    score_confidence: float | None = None
    completion_confidence: float | None = None
    star_recognition: StarRecognition | None = None
    score_recognition: ScoreRecognition | None = None
    reason: str = ""

    @property
    def terminal(self) -> bool:
        return self.state.terminal

    @property
    def mastered(self) -> bool:
        return self.state is GameState.VICTORY and self.complete and self.stars == 3

    @property
    def retry_required(self) -> bool:
        return self.action is OutcomeAction.RETRY

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "action": self.action.value,
            "terminal": self.terminal,
            "complete": self.complete,
            "mastered": self.mastered,
            "retry_required": self.retry_required,
            "stars": self.stars,
            "score": self.score,
            "score_confidence": self.score_confidence,
            "completion_confidence": self.completion_confidence,
            "reason": self.reason,
            "star_reason": (
                self.star_recognition.reason
                if self.star_recognition is not None
                else None
            ),
            "score_reason": (
                self.score_recognition.reason
                if self.score_recognition is not None
                else None
            ),
        }


class OutcomeEvaluator:
    def __init__(
        self,
        detector: GameStateDetector,
        completion: ResultCompletionDetector,
        stars: StarRecognizer,
        score: ScoreRecognizer,
    ) -> None:
        self.detector = detector
        self.completion = completion
        self.stars = stars
        self.score = score

    def evaluate(
        self,
        frame: NDArray[np.uint8],
        *,
        stabilized: bool = False,
    ) -> LevelResult:
        state = self.detector.detect(frame).state

        if state is GameState.PLAYING:
            return LevelResult(
                state=state,
                action=OutcomeAction.CONTINUE,
                complete=False,
                reason="playing",
            )

        if state is GameState.PAUSED:
            return LevelResult(
                state=state,
                action=OutcomeAction.RESUME,
                complete=False,
                reason="paused",
            )

        if state is GameState.TRANSITION:
            return LevelResult(
                state=state,
                action=OutcomeAction.WAIT,
                complete=False,
                reason="transition",
            )

        if state is GameState.DEFEAT:
            return LevelResult(
                state=state,
                action=OutcomeAction.RETRY,
                complete=True,
                reason="defeat",
            )

        if state is not GameState.VICTORY:
            return LevelResult(
                state=state,
                action=OutcomeAction.REOBSERVE,
                complete=False,
                reason="unknown_state",
            )

        confidence = self.completion.confidence(frame)

        if not stabilized:
            return LevelResult(
                state=state,
                action=OutcomeAction.WAIT,
                complete=False,
                completion_confidence=confidence,
                reason="not_stabilized",
            )

        if confidence < self.completion.threshold:
            return LevelResult(
                state=state,
                action=OutcomeAction.WAIT,
                complete=False,
                completion_confidence=confidence,
                reason="completion_marker_missing",
            )

        stars = self.stars.recognize(
            frame,
            state=state,
            stabilized=True,
        )

        score = self.score.recognize(
            frame,
            state=state,
            stabilized=True,
        )

        if not stars.valid:
            return LevelResult(
                state=state,
                action=OutcomeAction.REOBSERVE,
                complete=True,
                score=score.score,
                score_confidence=score.confidence,
                completion_confidence=confidence,
                star_recognition=stars,
                score_recognition=score,
                reason="uncertain_stars",
            )

        mastered = stars.mastered

        return LevelResult(
            state=state,
            action=(OutcomeAction.ADVANCE if mastered else OutcomeAction.RETRY),
            complete=True,
            stars=stars.count,
            score=score.score,
            score_confidence=score.confidence,
            completion_confidence=confidence,
            star_recognition=stars,
            score_recognition=score,
            reason=("three_stars" if mastered else "insufficient_stars"),
        )
