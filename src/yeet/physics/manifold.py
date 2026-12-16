from dataclasses import dataclass
from math import isfinite

from yeet.physics.contact import Contact
from yeet.physics.rigid_body import RigidBody
from yeet.physics.vector import Vec2


@dataclass(frozen=True, slots=True)
class ContactManifold:
    first: RigidBody
    second: RigidBody
    normal: Vec2
    penetration: float
    points: tuple[Vec2, ...]

    def __post_init__(self):
        if self.first is self.second:
            raise ValueError("Self collision")

        if abs(self.normal.length - 1.0) > 1e-6:
            raise ValueError("Invalid manifold normal")

        if not isfinite(self.penetration) or self.penetration < 0:
            raise ValueError("Invalid penetration")

        if not 1 <= len(self.points) <= 2:
            raise ValueError("Invalid contact point count")

    def contacts(self):
        return tuple(
            Contact(
                first=self.first,
                second=self.second,
                point=point,
                normal=self.normal,
                penetration=self.penetration,
            )
            for point in self.points
        )

    def flipped(self):
        return ContactManifold(
            first=self.second,
            second=self.first,
            normal=-self.normal,
            penetration=self.penetration,
            points=self.points,
        )


def manifold_from_contact(contact):
    return ContactManifold(
        first=contact.first,
        second=contact.second,
        normal=contact.normal,
        penetration=contact.penetration,
        points=(contact.point,),
    )
