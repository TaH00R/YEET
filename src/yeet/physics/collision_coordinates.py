from yeet.physics.collision import CollisionBox
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)


def to_collision_box(
    identifier: str,
    bbox: BoundingBox,
    coordinates: SlingshotCoordinates,
) -> CollisionBox:
    minimum = coordinates.to_relative(Point(bbox.x, bbox.bottom))

    maximum = coordinates.to_relative(Point(bbox.right, bbox.y))

    return CollisionBox(
        identifier=identifier,
        minimum=minimum,
        maximum=maximum,
    )
