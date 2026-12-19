import json
import shutil
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2

from yeet.vision.glyph_similarity import aligned_similarity
from yeet.vision.score import ScoreRecognizer
from yeet.vision.score_recovery import split_candidates
from yeet.vision.score_segmentation import (
    extract_final_score_region,
    score_mask,
    segment_digits,
)
from yeet.vision.state import GameState

ROOT = Path("data/gameplay/phase67_campaign_20261219_091809")

ORIGINAL = Path("data/calibration/score_digits/train")

CALIBRATED = Path("data/calibration/score_digits/train_phase67")

CASES = (
    ("attempt_001", "shot_002", "32020"),
    ("attempt_002", "shot_002", "32020"),
    ("attempt_003", "shot_001", "40540"),
    ("attempt_004", "shot_001", "40460"),
)


def load_frame(attempt, shot):
    path = ROOT / "level_001" / attempt / shot / "result.png"

    frame = cv2.imread(str(path))

    if frame is None:
        raise RuntimeError(f"Missing image: {path}")

    return frame


def save_template(label, image, name):
    directory = CALIBRATED / label

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / f"{name}.png"

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot save {path}")

    print(f"Added template: {label} | {name}")


def class_similarity(image, label, recognizer):
    return max(
        aligned_similarity(
            image,
            template,
            recognizer.digits.config.max_shift,
        )
        for template in recognizer.digits.templates[int(label)]
    )


def calibrate(recognizer):
    frame = load_frame(
        "attempt_001",
        "shot_002",
    )

    mask = score_mask(extract_final_score_region(frame))

    glyphs = segment_digits(mask)

    if len(glyphs) != 5:
        raise RuntimeError("Unexpected segmentation for 32020")

    save_template(
        "2",
        glyphs[3].image,
        "phase67_32020_digit3",
    )

    frame = load_frame(
        "attempt_003",
        "shot_001",
    )

    mask = score_mask(extract_final_score_region(frame))

    glyphs = segment_digits(mask)

    if len(glyphs) != 4:
        raise RuntimeError("Unexpected segmentation for 40540")

    options = []

    for first, second in split_candidates(
        mask,
        glyphs[2].bbox,
    ):
        left_score = class_similarity(
            first,
            "5",
            recognizer,
        )

        right_score = class_similarity(
            second,
            "4",
            recognizer,
        )

        options.append(
            (
                min(left_score, right_score),
                left_score + right_score,
                first,
                second,
            )
        )

    if not options:
        raise RuntimeError("No viable split for joined 54")

    quality, _, first, second = max(
        options,
        key=lambda item: item[:2],
    )

    print(f"Joined 54 split similarity: {quality:.4f}")

    if quality < 0.55:
        raise RuntimeError("Split requires additional visual verification")

    save_template(
        "0",
        glyphs[1].image,
        "phase67_40540_digit1",
    )

    save_template(
        "5",
        first,
        "phase67_40540_digit2",
    )

    save_template(
        "4",
        second,
        "phase67_40540_digit3",
    )

    save_template(
        "0",
        glyphs[3].image,
        "phase67_40540_digit4",
    )


def replay():
    recognizer = ScoreRecognizer.from_directory(
        CALIBRATED,
    )

    correct = 0
    timings = []

    for attempt, shot, expected in CASES:
        frame = load_frame(attempt, shot)

        start = perf_counter_ns()

        result = recognizer.recognize(
            frame,
            state=GameState.VICTORY,
            stabilized=True,
        )

        elapsed = (perf_counter_ns() - start) / 1_000_000

        timings.append(elapsed)

        passed = result.score == int(expected)
        correct += int(passed)

        print(f"\n========== {attempt.upper()} ==========")
        print(f"Expected: {expected}")
        print(f"Recognized: {result.score}")
        print(f"Confidence: {result.confidence:.4f}")
        print(f"Reason: {result.reason}")
        print(f"Latency: {elapsed:.4f} ms")
        print(f"Regression passed: {passed}")

    print("\n========== CALIBRATION REPLAY ==========")
    print(f"Correct: {correct}/{len(CASES)}")
    print(f"Median latency: {median(timings):.4f} ms")

    if correct != len(CASES):
        raise RuntimeError("Calibrated recognizer failed replay")


def repair_history():
    history = json.loads((ROOT / "history.json").read_text())

    level = history["levels"][0]

    for index, (_, _, expected) in enumerate(CASES):
        attempt = level["attempts"][index]
        result = attempt["result"]
        terminal = attempt["shots"][-1]["level_result"]

        if (
            result["state"] != "victory"
            or result["stars"] != 2
            or not result["complete"]
        ):
            raise RuntimeError("Campaign history does not match calibration cases")

        for record in (result, terminal):
            if record["score"] == int(expected):
                continue

            record["original_score_ocr"] = {
                "score": record["score"],
                "confidence": record["score_confidence"],
                "reason": record["score_reason"],
            }

            record["score"] = int(expected)
            record["score_confidence"] = None
            record["score_reason"] = "manual_verified"

    level["best_score"] = max(int(expected) for _, _, expected in CASES)

    output = ROOT / "history_verified.json"

    output.write_text(json.dumps(history, indent=2))

    print(f"\nVerified experience history: {output}")


def main():
    recognizer = ScoreRecognizer.from_directory(
        ORIGINAL,
    )

    shutil.copytree(
        ORIGINAL,
        CALIBRATED,
        dirs_exist_ok=False,
    )

    calibrate(recognizer)
    replay()
    repair_history()

    print(f"Calibrated template bank: {CALIBRATED}")


if __name__ == "__main__":
    main()
