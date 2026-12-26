from itertools import pairwise
from math import dist

import numpy as np
from scipy.ndimage import find_objects, label


def locate_split_components(reference, image, center, scale):
    height, width = image.shape[:2]
    cx, cy = center

    rx = round(100 * scale)
    ry = round(75 * scale)

    x0 = max(0, round(cx) - rx)
    y0 = max(0, round(cy) - ry)

    x1 = min(width, round(cx) + rx)
    y1 = min(height, round(cy) + ry)

    if x1 <= x0 or y1 <= y0:
        return []

    pixels = image[y0:y1, x0:x1].astype(np.int32)
    base = reference[y0:y1, x0:x1].astype(np.int32)

    b, g, r = pixels.transpose(2, 0, 1)

    changed = (
        np.max(
            np.abs(pixels - base),
            axis=2,
        )
        >= 25
    )

    orange = (r >= 110) & (r - g >= 15) & (g - b >= 20) & (r - b >= 45) & changed

    blue = (
        (b >= 60)
        & (b - r >= 25)
        & (g - r >= 10)
        & (b >= g)
        & ((b - r) * 255 >= 90 * b)
        & changed
    )

    labels, _ = label(
        orange,
        np.ones((3, 3), dtype=np.uint8),
    )

    points = []

    for index, region in enumerate(find_objects(labels), 1):
        if region is None:
            continue

        ys, xs = np.where(labels[region] == index)

        area = len(xs)

        if not (max(4, round(12 * scale**2)) <= area <= round(120 * scale**2)):
            continue

        x = xs.mean() + region[1].start
        y = ys.mean() + region[0].start

        reach = max(4, round(12 * scale))

        local = blue[
            max(0, round(y) - reach) : round(y) + reach + 1,
            max(0, round(x) - reach) : round(x) + reach + 1,
        ]

        if np.count_nonzero(local) < max(4, round(10 * scale**2)):
            continue

        points.append((float(x + x0), float(y + y0)))

    return points


SPLIT_OBSERVATION_WINDOW = 0.35


def verify_split_effect(frames, samples, scale, activation_interval):
    failure = {
        "verified": False,
        "reason": "insufficient_split_evidence",
        "evidence_times": [],
    }

    if (
        len(frames) != len(samples)
        or len(frames) < 3
        or not activation_interval
        or not 0 < scale <= 3
    ):
        return failure

    start, end = activation_interval

    reference = frames[0]
    pre = []
    previous = None

    for image, sample in zip(frames, samples, strict=True):
        elapsed = sample["elapsed"]

        if elapsed < start - 0.25:
            continue

        if elapsed > end + SPLIT_OBSERVATION_WINDOW:
            break

        if image.shape != reference.shape:
            return failure

        difference = np.max(
            np.abs(
                image[::16, ::16].astype(np.int32)
                - reference[::16, ::16].astype(np.int32)
            ),
            axis=2,
        )

        if np.mean(difference >= 25) > 0.10:
            return failure

        points = locate_split_components(
            reference,
            image,
            sample["expected"],
            scale,
        )

        if elapsed < start:
            if len(points) == 1:
                pre.append(points[0])

            continue

        if elapsed < end:
            continue

        if not pre or len(points) != 3:
            previous = None
            continue

        group = sorted(points, key=lambda point: point[1])

        spread = group[-1][1] - group[0][1]

        if (
            any(b[1] - a[1] < 7 * scale for a, b in pairwise(group))
            or max(x for x, y in group) - min(x for x, y in group)
            > max(30 * scale, 1.25 * spread)
            or spread > 80 * scale
            or min(x for x, y in group) <= pre[-1][0]
        ):
            previous = None
            continue

        if previous is not None:
            time_before, prior, prior_spread = previous
            dt = elapsed - time_before

            if (
                0 < dt <= 0.13
                and spread >= prior_spread + scale
                and all(
                    50 * scale * dt < b[0] - a[0] < 900 * scale * dt
                    and abs(b[1] - a[1]) <= 500 * scale * dt + 4
                    for a, b in zip(prior, group, strict=True)
                )
            ):
                return {
                    "verified": True,
                    "reason": "three_diverging_projectiles",
                    "evidence_times": [time_before, elapsed],
                    "spans_px": [prior_spread, spread],
                }

        previous = (elapsed, group, spread)

    return failure


def verify_dash_effect(samples, activation_interval, minimum_ratio=1.2):
    failure = {
        "verified": False,
        "reason": "insufficient_dash_evidence",
        "evidence_times": [],
    }

    if not activation_interval:
        return failure

    observed = [
        sample
        for sample in samples
        if sample["elapsed"] > activation_interval[1] and sample["observed"] is not None
    ]

    ratios = []

    for before, after in pairwise(observed[:3]):
        expected = dist(before["expected"], after["expected"])

        if expected <= 0 or after["observed"][0] <= before["observed"][0]:
            return failure

        ratios.append(dist(before["observed"], after["observed"]) / expected)

    if len(ratios) < 2 or min(ratios) < minimum_ratio:
        return failure

    return {
        "verified": True,
        "reason": "sustained_speed_increase",
        "evidence_times": [sample["elapsed"] for sample in observed[:3]],
        "speed_ratios": ratios,
    }
