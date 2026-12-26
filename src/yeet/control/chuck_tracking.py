import cv2
import numpy as np

from yeet.world.abilities import BirdAbility
from yeet.world.geometry import Point


def yellow_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    return cv2.inRange(
        hsv,
        np.array([17, 130, 130], dtype=np.uint8),
        np.array([39, 255, 255], dtype=np.uint8),
    )


def locate_colored_bird(
    reference,
    image,
    expected,
    color_mask,
    tolerance=36,
    minimum_area=20,
    maximum_area=1000,
):
    height, width = image.shape[:2]

    x0 = max(0, round(expected.x - tolerance))
    y0 = max(0, round(expected.y - tolerance))
    x1 = min(width, round(expected.x + tolerance))
    y1 = min(height, round(expected.y + tolerance))

    if x1 <= x0 or y1 <= y0:
        return None

    current = image[y0:y1, x0:x1]
    before = reference[y0:y1, x0:x1]

    difference = cv2.absdiff(current, before)

    motion = (difference.max(axis=2) >= 30).astype(np.uint8) * 255

    mask = cv2.bitwise_and(
        color_mask(current),
        motion,
    )

    count, _, stats, centers = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )

    candidates = []

    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        w = stats[index, cv2.CC_STAT_WIDTH]
        h = stats[index, cv2.CC_STAT_HEIGHT]

        if not minimum_area <= area <= maximum_area:
            continue

        if not 0.35 <= w / h <= 3.0:
            continue

        if area / (w * h) < 0.25:
            continue

        center = Point(
            float(centers[index][0] + x0),
            float(centers[index][1] + y0),
        )

        error = center.distance_to(expected)

        if error <= tolerance:
            candidates.append((error, center))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])

    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 8.0:
        return None

    return candidates[0][1]


def screen_prediction(projectile, anchor, scale, elapsed):
    position = projectile.position_at(elapsed)

    return Point(
        anchor.x + position.x * scale,
        anchor.y - position.y * scale,
    )


def adaptive_tracking_center(history, timestamp, nominal):
    if len(history) < 3:
        return nominal

    recent = history[-4:]
    horizon = timestamp - recent[-1][0]

    if not 0 < horizon <= 0.15:
        return nominal

    count = len(recent)

    mean_t = sum(row[0] for row in recent) / count
    mean_x = sum(row[1] for row in recent) / count
    mean_y = sum(row[2] for row in recent) / count

    variance = sum((row[0] - mean_t) ** 2 for row in recent)

    if variance <= 1e-9:
        return nominal

    vx = sum((row[0] - mean_t) * (row[1] - mean_x) for row in recent) / variance

    vy = sum((row[0] - mean_t) * (row[2] - mean_y) for row in recent) / variance

    if vx <= 0:
        return nominal

    center = Point(
        mean_x + vx * (timestamp - mean_t),
        mean_y + vy * (timestamp - mean_t),
    )

    if center.distance_to(nominal) > 90:
        return nominal

    return center


def blue_mask(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    return cv2.inRange(
        hsv,
        np.array([90, 90, 100], dtype=np.uint8),
        np.array([120, 255, 255], dtype=np.uint8),
    )


def locate_chuck(reference, image, expected, tolerance=36):
    return locate_colored_bird(
        reference,
        image,
        expected,
        yellow_mask,
        tolerance=tolerance,
    )


def locate_blues(reference, image, expected, tolerance=36):
    return locate_colored_bird(
        reference,
        image,
        expected,
        blue_mask,
        tolerance=tolerance,
        minimum_area=12,
    )


TRACKING_PROFILES = {
    BirdAbility.EXPLODE: (
        (0, 0, 12),
        (179, 100, 65),
        30,
        3500,
    ),
    BirdAbility.EGG_DROP: (
        (0, 0, 205),
        (179, 45, 255),
        30,
        3000,
    ),
    BirdAbility.BOOMERANG: (
        (45, 100, 90),
        (85, 255, 255),
        20,
        2200,
    ),
    BirdAbility.INFLATE: (
        (11, 150, 130),
        (21, 255, 255),
        12,
        1000,
    ),
    BirdAbility.BUBBLE_LIFT: (
        (145, 70, 140),
        (169, 255, 255),
        16,
        1500,
    ),
}


def locate_ability(
    reference,
    image,
    expected,
    ability,
    tolerance=36,
):
    if ability == BirdAbility.ACCELERATE:
        return locate_chuck(
            reference,
            image,
            expected,
            tolerance=tolerance,
        )

    if ability == BirdAbility.SPLIT:
        return locate_blues(
            reference,
            image,
            expected,
            tolerance=tolerance,
        )

    profile = TRACKING_PROFILES.get(ability)

    if profile is None:
        return None

    lower, upper, minimum_area, maximum_area = profile

    def mask(image):
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        return cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )

    return locate_colored_bird(
        reference,
        image,
        expected,
        mask,
        tolerance=tolerance,
        minimum_area=minimum_area,
        maximum_area=maximum_area,
    )
