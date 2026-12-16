from collections import Counter
from pathlib import Path

import cv2

from yeet.vision.digits import DigitConfig, DigitRecognizer
from yeet.vision.glyph_similarity import aligned_similarity

ROOT = Path("data/calibration/score_digits/train")
UNKNOWN = Path("data/calibration/clustered_001/unknown")

THRESHOLDS = (
    0.70,
    0.72,
    0.74,
    0.76,
    0.78,
    0.80,
    0.82,
    0.84,
)


def load_image(path):
    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    return image


def load_samples():
    return [
        (digit, load_image(path))
        for digit in range(10)
        for path in sorted((ROOT / str(digit)).glob("*.png"))
    ]


def load_malformed():
    return [
        load_image(path)
        for cluster in (
            "cluster_004",
            "cluster_005",
            "cluster_007",
        )
        for path in sorted((UNKNOWN / cluster).glob("*.png"))
        if path.name != "representative.png"
    ]


def pairwise_scores(samples):
    scores = {}

    for i, (_, first) in enumerate(samples):
        for j in range(i + 1, len(samples)):
            _, second = samples[j]

            similarity = aligned_similarity(
                first,
                second,
                max_shift=1,
            )

            scores[i, j] = similarity
            scores[j, i] = similarity

    return scores


def leave_one_out(samples, scores, threshold):
    distribution = Counter(digit for digit, _ in samples)

    correct = 0
    incorrect = 0
    rejected = 0
    skipped = 0

    for i, (expected, _) in enumerate(samples):
        if distribution[expected] < 2:
            skipped += 1
            continue

        classes = {}

        for j, (digit, _) in enumerate(samples):
            if i == j:
                continue

            similarity = scores[i, j]

            classes[digit] = max(
                classes.get(digit, 0.0),
                similarity,
            )

        ranked = sorted(
            classes.items(),
            key=lambda item: (-item[1], item[0]),
        )

        candidate, best = ranked[0]
        margin = best - ranked[1][1]

        if best < threshold or margin < 0.10:
            rejected += 1
        elif candidate == expected:
            correct += 1
        else:
            incorrect += 1

    return correct, incorrect, rejected, skipped


def main():
    samples = load_samples()
    malformed = load_malformed()
    scores = pairwise_scores(samples)

    print("========== DATASET ==========")
    print(f"Templates: {len(samples)}")
    print(f"Malformed glyphs: {len(malformed)}")

    print("\n========== THRESHOLD COMPARISON ==========")

    for threshold in THRESHOLDS:
        correct, incorrect, rejected, skipped = leave_one_out(
            samples,
            scores,
            threshold,
        )

        recognizer = DigitRecognizer.from_directory(
            ROOT,
            DigitConfig(
                min_similarity=threshold,
                min_margin=0.10,
                max_shift=1,
            ),
        )

        malformed_rejected = sum(
            not recognizer.recognize(image).valid for image in malformed
        )

        print(
            f"Threshold: {threshold:.2f} | "
            f"Correct: {correct:2d} | "
            f"Incorrect: {incorrect:2d} | "
            f"Rejected: {rejected:2d} | "
            f"Malformed: "
            f"{malformed_rejected}/{len(malformed)} | "
            f"Skipped: {skipped}"
        )


if __name__ == "__main__":
    main()
