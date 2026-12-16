from dataclasses import dataclass
from math import cos, sin

from yeet.physics.rigid_body import BodyShape
from yeet.physics.vector import Vec2


@dataclass(frozen=True, slots=True)
class Projection:
    minimum: float
    maximum: float

    def overlap(self, other):
        return min(
            self.maximum - other.minimum,
            other.maximum - self.minimum,
        )


@dataclass(frozen=True, slots=True)
class RigidBounds:
    minimum: Vec2
    maximum: Vec2

    def overlaps(self, other):
        return (
            self.minimum.x <= other.maximum.x
            and self.maximum.x >= other.minimum.x
            and self.minimum.y <= other.maximum.y
            and self.maximum.y >= other.minimum.y
        )


def body_axes(body):
    c = cos(body.angle)
    s = sin(body.angle)

    return (
        Vec2(c, s),
        Vec2(-s, c),
    )


def to_local(body, point):
    offset = point - body.position
    horizontal, vertical = body_axes(body)

    return Vec2(
        offset.dot(horizontal),
        offset.dot(vertical),
    )


def to_world(body, point):
    horizontal, vertical = body_axes(body)

    return body.position + horizontal * point.x + vertical * point.y


def rectangle_vertices(body):
    if body.shape is not BodyShape.RECTANGLE:
        raise ValueError("Expected rectangular body")

    hw = body.width / 2
    hh = body.height / 2

    return tuple(
        to_world(body, point)
        for point in (
            Vec2(-hw, -hh),
            Vec2(hw, -hh),
            Vec2(hw, hh),
            Vec2(-hw, hh),
        )
    )


def project_vertices(vertices, axis):
    if not vertices:
        raise ValueError("Empty vertex collection")

    values = tuple(vertex.dot(axis) for vertex in vertices)

    return Projection(
        min(values),
        max(values),
    )


def project_body(body, axis):
    if body.shape is BodyShape.CIRCLE:
        center = body.position.dot(axis)
        extent = body.radius * axis.length

        return Projection(
            center - extent,
            center + extent,
        )

    return project_vertices(
        rectangle_vertices(body),
        axis,
    )


def body_bounds(body):
    if body.shape is BodyShape.CIRCLE:
        extent = Vec2(
            body.radius,
            body.radius,
        )

        return RigidBounds(
            body.position - extent,
            body.position + extent,
        )

    vertices = rectangle_vertices(body)

    return RigidBounds(
        Vec2(
            min(point.x for point in vertices),
            min(point.y for point in vertices),
        ),
        Vec2(
            max(point.x for point in vertices),
            max(point.y for point in vertices),
        ),
    )


def closest_rectangle_point(body, point):
    if body.shape is not BodyShape.RECTANGLE:
        raise ValueError("Expected rectangular body")

    local = to_local(body, point)

    hw = body.width / 2
    hh = body.height / 2

    closest = Vec2(
        max(-hw, min(hw, local.x)),
        max(-hh, min(hh, local.y)),
    )

    return to_world(body, closest)
