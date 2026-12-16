from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import cv2

from yeet.vision.glyph_similarity import aligned_similarity

ROOT = Path("data/calibration/score_digits/train")


def load_samples():
    samples = []

    for digit in range(10):
        for path in sorted((ROOT / str(digit)).glob("*.png")):
            image = cv2.imread(
                str(path),
                cv2.IMREAD_GRAYSCALE,
            )

            if image is None:
                raise RuntimeError(f"Cannot read {path}")

            samples.append((digit, image, path.name))

    return samples


def evaluate(samples, shift):
    same = []
    different = []
    timings = []
    scores = {}

    for i, (label_a, image_a, _) in enumerate(samples):
        for j in range(i + 1, len(samples)):
            label_b, image_b, _ = samples[j]

            start = perf_counter_ns()

            similarity = aligned_similarity(
                image_a,
                image_b,
                max_shift=shift,
            )

            timings.append((perf_counter_ns() - start) / 1e3)

            scores[i, j] = similarity
            scores[j, i] = similarity

            if label_a == label_b:
                same.append(similarity)
            else:
                different.append(similarity)

    distribution = Counter(label for label, _, _ in samples)

    correct = 0
    incorrect = 0
    rejected = 0
    skipped = 0
    margins = []

    for i, (label, _, name) in enumerate(samples):
        if distribution[label] < 2:
            skipped += 1
            continue

        class_scores = {}

        for j, (candidate, _, _) in enumerate(samples):
            if i == j:
                continue

            similarity = scores[i, j]

            class_scores[candidate] = max(
                class_scores.get(candidate, 0.0),
                similarity,
            )

        ranked = sorted(
            class_scores.items(),
            key=lambda item: (-item[1], item[0]),
        )

        candidate, best = ranked[0]
        margin = best - ranked[1][1]

        margins.append(margin)

        accepted = best >= 0.80 and margin >= 0.10

        if not accepted:
            rejected += 1

            print(
                f"Rejected: {name} | "
                f"Expected: {label} | "
                f"Candidate: {candidate} | "
                f"Similarity: {best:.6f} | "
                f"Margin: {margin:.6f}"
            )

        elif candidate == label:
            correct += 1

        else:
            incorrect += 1

            print(f"Incorrect: {name} | Expected: {label} | Recognized: {candidate}")

    return {
        "shift": shift,
        "same_min": min(same),
        "same_median": median(same),
        "different_max": max(different),
        "gap": min(same) - max(different),
        "correct": correct,
        "incorrect": incorrect,
        "rejected": rejected,
        "skipped": skipped,
        "min_margin": min(margins),
        "latency_us": median(timings),
    }


def main():
    samples = load_samples()

    print("========== DATASET ==========")
    print(f"Templates: {len(samples)}")
    print(f"Classes: {len({s[0] for s in samples})}")

    results = []

    for shift in range(5):
        print(f"\n========== SHIFT {shift} ==========")

        result = evaluate(samples, shift)
        results.append(result)

        for name, value in result.items():
            if isinstance(value, float):
                print(f"{name}: {value:.6f}")
            else:
                print(f"{name}: {value}")

    print("\n========== COMPARISON ==========")

    for result in results:
        print(
            f"Shift: {result['shift']} | "
            f"Correct: {result['correct']} | "
            f"Incorrect: {result['incorrect']} | "
            f"Rejected: {result['rejected']} | "
            f"Gap: {result['gap']:.6f} | "
            f"Latency: {result['latency_us']:.2f} us"
        )


if __name__ == "__main__":
    main()
