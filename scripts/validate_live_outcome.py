import argparse
import json
from pathlib import Path
from time import monotonic, sleep

import cv2

from yeet.capture.screen import capture_frame
from yeet.capture.window import focus_game_window
from yeet.vision.outcome import OutcomeEvaluator
from yeet.vision.result_completion import ResultCompletionDetector
from yeet.vision.result_stability import ResultStabilizer
from yeet.vision.score import ScoreRecognizer
from yeet.vision.stars import StarRecognizer
from yeet.vision.state import GameState, GameStateDetector


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--expected-stars",
        type=int,
        choices=[1, 2, 3],
    )

    parser.add_argument(
        "--expected-score",
        type=int,
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    window = focus_game_window()

    detector = GameStateDetector()
    completion = ResultCompletionDetector()

    evaluator = OutcomeEvaluator(
        detector=detector,
        completion=completion,
        stars=StarRecognizer(),
        score=ScoreRecognizer.from_directory(
            Path("data/calibration/score_digits/train")
        ),
    )

    def capture():
        return capture_frame(window)

    print("Waiting for terminal game state...", flush=True)

    deadline = monotonic() + 10.0
    sleep(0.5)

    while True:
        frame = capture()
        detection = detector.detect(frame)
        state = detection.state

        print(f"State: {state.value}")

        for name in (
            "resume",
            "pause",
            "victory",
            "defeat",
            "transition",
        ):
            match = getattr(detection, name)

            if match is not None:
                print(f"  {name}: {match.confidence:.6f}")

        if state.terminal:
            break

        if monotonic() >= deadline:
            args.output.mkdir(parents=True)

            output = args.output / "unknown_state.png"

            if not cv2.imwrite(str(output), frame):
                raise RuntimeError("Unable to save diagnostic frame")

            raise RuntimeError(
                f"Terminal state not detected. Diagnostic screenshot: {output}"
            )

        sleep(0.25)

    print(f"Initial state: {state.value}")

    stabilized = False

    if state is GameState.VICTORY:
        stability = ResultStabilizer().wait(
            capture,
            is_victory=lambda image: detector.detect(image).state is GameState.VICTORY,
            is_complete=completion.detected,
        )

        frame = stability.frame
        stabilized = True

        print(f"Stabilized in: {stability.elapsed_seconds:.3f}s")

        print(
            "Star coverages: "
            + ", ".join(f"{value:.4%}" for value in stability.star_coverages)
        )

    result = evaluator.evaluate(
        frame,
        stabilized=stabilized,
    )

    if result.state is not state:
        raise RuntimeError("Terminal state changed")

    args.output.mkdir(parents=True)

    if not cv2.imwrite(
        str(args.output / "result.png"),
        frame,
    ):
        raise RuntimeError("Unable to save result")

    report = result.to_dict()

    (args.output / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== OUTCOME ==========")
    print(json.dumps(report, indent=2))

    if args.expected_stars is not None:
        assert result.stars == args.expected_stars

    if args.expected_score is not None:
        assert result.score == args.expected_score

    print(f"\nResults: {args.output}")


if __name__ == "__main__":
    main()
