from dataclasses import dataclass
from math import cos, radians, sin

import cv2
import numpy as np

from yeet.physics.launch_model import LaunchModel
from yeet.world.geometry import Point

TURNS = tuple(step * 0.25 for step in range(-8, 9))
MINIMUM_POINTS = 10
MAXIMUM_DEVIATION = 45.0
RECENT_SHOTS = 6


@dataclass(frozen=True, slots=True)
class TurnedLaunchModel:
    model: LaunchModel
    angle: float

    @property
    def saturation_distance(self) -> float | None:
        return self.model.saturation_distance

    def predict(self, pullback: Point) -> Point:
        return turn(self.model.predict(pullback), self.angle)


def turn(velocity, angle):
    c, s = cos(radians(angle)), sin(radians(angle))

    return Point(velocity.x * c - velocity.y * s, velocity.x * s + velocity.y * c)


def trail_points(before, after):
    """Centers of the white dots the game draws along the last flight."""
    if before is None or after is None or before.shape != after.shape:
        return np.empty((0, 2))

    mask = (cv2.absdiff(before, after).max(axis=2) >= 12) & (after.min(axis=2) >= 170)
    _, _, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    area = stats[:, cv2.CC_STAT_AREA]
    dots = (
        (area >= 3)
        & (area <= 60)
        & (stats[:, cv2.CC_STAT_WIDTH] <= 9)
        & (stats[:, cv2.CC_STAT_HEIGHT] <= 9)
    )
    dots[0] = False

    return centers[dots]


def trail_deviation(points, origin, velocity, gravity):
    time = (points[:, 0] - origin.x) / velocity.x
    height = origin.y + velocity.y * time - 0.5 * gravity * time**2
    slope = (velocity.y - gravity * time) / velocity.x

    return (points[:, 1] - height) / np.hypot(1.0, slope)


def aim_errors(points, anchor, scale, projectile, until=None):
    """Median distance between the trail and the predicted path for every turn."""
    if len(points) < MINIMUM_POINTS or projectile.velocity.x <= 0:
        return None

    relative = np.column_stack(
        ((points[:, 0] - anchor.x) / scale, (anchor.y - points[:, 1]) / scale)
    )
    origin, velocity = projectile.origin, projectile.velocity
    end = 700.0 if until is None else origin.x + velocity.x * (until - 0.03)
    relative = relative[(relative[:, 0] > origin.x + 25) & (relative[:, 0] < end)]
    deviation = trail_deviation(relative, origin, velocity, projectile.gravity)
    relative = relative[np.abs(deviation) < MAXIMUM_DEVIATION]

    if len(relative) < MINIMUM_POINTS:
        return None

    return [
        float(
            np.median(
                np.abs(
                    trail_deviation(
                        relative, origin, turn(velocity, angle), projectile.gravity
                    )
                )
            )
        )
        for angle in TURNS
    ]


def aim_correction(attempts):
    """The launch turn that best explains the latest flights on a level."""
    measured = [
        shot["aim_errors"]
        for attempt in attempts
        for shot in attempt.get("shots", ())
        if shot.get("aim_errors")
    ]

    if not measured:
        return 0.0

    cost = np.median(measured[-RECENT_SHOTS:], axis=0)
    cost = cost + np.square(TURNS) / len(measured)

    return TURNS[int(cost.argmin())]
