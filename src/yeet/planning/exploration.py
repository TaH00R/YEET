from math import hypot

from yeet.physics.shot_planner import ShotDomain
from yeet.planning.experience import best_experiences


def parameter_distance(first, second):
    return hypot(
        (first[0] - second[0]) / 5.0,
        (first[1] - second[1]) / 3.0,
    )


def inside_domain(distance, angle, domain):
    return (
        domain.minimum_distance <= distance <= domain.maximum_distance
        and domain.minimum_angle <= angle <= domain.maximum_angle
    )


def already_attempted(
    distance,
    angle,
    excluded,
    distance_tolerance=0.5,
    angle_tolerance=0.4,
):
    return any(
        abs(distance - old_distance) <= distance_tolerance
        and abs(angle - old_angle) <= angle_tolerance
        for old_distance, old_angle in excluded
    )


def propose_parameters(
    experiences,
    excluded,
    domain: ShotDomain,
):
    proposals = []
    seen = set()

    def add(distance, angle):
        if not inside_domain(distance, angle, domain):
            return

        key = (
            round(distance, 3),
            round(angle, 3),
        )

        if key in seen:
            return

        if already_attempted(*key, excluded):
            return

        seen.add(key)
        proposals.append(key)

    for experience in best_experiences(experiences):
        if experience.stars == 0:
            continue

        for distance_step, angle_step in (
            (1.0, 0.5),
            (2.0, 1.0),
            (4.0, 2.0),
            (8.0, 4.0),
            (12.0, 6.0),
        ):
            for dx, dy in (
                (0, -1),
                (0, 1),
                (-1, 0),
                (1, 0),
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            ):
                add(
                    experience.distance + dx * distance_step,
                    experience.angle + dy * angle_step,
                )

    for distance_index in range(9):
        distance = (
            domain.minimum_distance
            + (domain.maximum_distance - domain.minimum_distance) * distance_index / 8
        )

        for angle_index in range(13):
            angle = (
                domain.minimum_angle
                + (domain.maximum_angle - domain.minimum_angle) * angle_index / 12
            )

            add(distance, angle)

    return tuple(proposals)
