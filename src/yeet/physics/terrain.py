import itertools
from dataclasses import dataclass
from math import atan2, isfinite

from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.vector import Vec2


@dataclass(frozen=True, slots=True)
class TerrainSegment:
    start: Vec2
    end: Vec2
    friction: float = 0.8
    restitution: float = 0.0
    thickness: float = 20.0

    def __post_init__(self):
        if self.end.x <= self.start.x:
            raise ValueError("Terrain must run from left to right")

        if not isfinite(self.thickness) or self.thickness <= 0:
            raise ValueError("Invalid terrain thickness")

        if not isfinite(self.friction) or self.friction < 0:
            raise ValueError("Invalid friction")

        if not 0 <= self.restitution <= 1:
            raise ValueError("Invalid restitution")

    @property
    def length(self):
        return (self.end - self.start).length

    @property
    def tangent(self):
        return (self.end - self.start).normalized()

    @property
    def normal(self):
        return self.tangent.perpendicular()

    @property
    def angle(self):
        delta = self.end - self.start
        return atan2(delta.y, delta.x)

    def to_body(self, identifier):
        midpoint = (self.start + self.end) / 2
        center = midpoint - self.normal * (self.thickness / 2)

        return RigidBody(
            identifier=identifier,
            shape=BodyShape.RECTANGLE,
            position=center,
            mass=1.0,
            width=self.length,
            height=self.thickness,
            angle=self.angle,
            friction=self.friction,
            restitution=self.restitution,
            static=True,
        )


def terrain_from_points(
    points,
    *,
    start_id=-1,
    thickness=20.0,
    friction=0.8,
    restitution=0.0,
):
    points = tuple(points)

    if len(points) < 2:
        raise ValueError("At least two terrain points required")

    return tuple(
        TerrainSegment(
            start=first,
            end=second,
            thickness=thickness,
            friction=friction,
            restitution=restitution,
        ).to_body(start_id - index)
        for index, (first, second) in enumerate(itertools.pairwise(points))
    )


def flat_ground(
    left,
    right,
    height=0.0,
    *,
    identifier=-1,
    thickness=50.0,
    friction=0.8,
):
    return TerrainSegment(
        start=Vec2(left, height),
        end=Vec2(right, height),
        thickness=thickness,
        friction=friction,
    ).to_body(identifier)
