import numpy as np

from yeet.vision.score_segmentation import normalize_glyph


def split_candidates(mask, bbox):
    x, y, width, height = bbox

    if width / height < 0.85:
        return

    region = mask[
        y : y + height,
        x : x + width,
    ]

    lower = max(1, round(width * 0.35))
    upper = min(width - 1, round(width * 0.65))

    for cut in range(lower, upper + 1):
        halves = (
            region[:, :cut],
            region[:, cut:],
        )

        if any(
            np.count_nonzero(np.any(part, axis=1)) < height * 0.70
            or np.count_nonzero(np.any(part, axis=0)) < height * 0.20
            for part in halves
        ):
            continue

        yield tuple(normalize_glyph(part) for part in halves)


def recognize_joined(mask, bbox, recognizer):
    alternatives = {}

    for first, second in split_candidates(mask, bbox):
        pair = (
            recognizer.recognize(first),
            recognizer.recognize(second),
        )

        if not all(item.valid for item in pair):
            continue

        key = tuple(item.digit for item in pair)

        quality = min(item.similarity for item in pair)

        if key not in alternatives or quality > alternatives[key][0]:
            alternatives[key] = quality, pair

    ranked = sorted(
        alternatives.values(),
        key=lambda item: item[0],
        reverse=True,
    )

    if not ranked:
        return ()

    if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.03:
        return ()

    return ranked[0][1]
