from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class ShotExperience:
    distance: float
    angle: float
    stars: int
    score: int | None
    shots: int

    def __post_init__(self):
        if not isfinite(self.distance) or self.distance <= 0:
            raise ValueError("Invalid distance")

        if not isfinite(self.angle):
            raise ValueError("Invalid angle")

        if type(self.stars) is not int or not 0 <= self.stars <= 3:
            raise ValueError("Invalid star count")

        if self.score is not None and (type(self.score) is not int or self.score < 0):
            raise ValueError("Invalid score")

        if type(self.shots) is not int or self.shots < 1:
            raise ValueError("Invalid shot count")

    @property
    def quality(self):
        return (
            self.stars,
            self.score if self.score is not None else -1,
            -self.shots,
        )


def extract_experiences(attempts):
    experiences = []

    for attempt in attempts:
        result = attempt.get("result")

        if not result or not result.get("complete"):
            continue

        if result.get("state") not in ("victory", "defeat"):
            continue

        reports = [
            report
            for report in attempt.get("shots", [])
            if report.get("executed") is True
        ]

        if not reports:
            continue

        opening = reports[0].get("shot")

        if opening is None:
            continue

        stars = result.get("stars")

        if result["state"] == "defeat":
            stars = 0

        if stars is None:
            continue

        experiences.append(
            ShotExperience(
                distance=float(opening["distance"]),
                angle=float(opening["angle"]),
                stars=stars,
                score=result.get("score"),
                shots=len(reports),
            )
        )

    return tuple(experiences)


def best_experiences(experiences, count=3):
    if count < 1:
        raise ValueError("Invalid experience count")

    return tuple(
        sorted(
            experiences,
            key=lambda item: item.quality,
            reverse=True,
        )[:count]
    )
