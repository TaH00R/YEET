from dataclasses import dataclass
from math import isfinite, sqrt

from yeet.physics.rigid_body import RigidBody
from yeet.physics.vector import Vec2


@dataclass(frozen=True, slots=True)
class Contact:
    first: RigidBody
    second: RigidBody
    point: Vec2
    normal: Vec2
    penetration: float

    def __post_init__(self):
        if self.first is self.second:
            raise ValueError("Self collision")

        if abs(self.normal.length - 1.0) > 1e-6:
            raise ValueError("Normal must be normalized")

        if not isfinite(self.penetration) or self.penetration < 0:
            raise ValueError("Invalid penetration")


@dataclass(frozen=True, slots=True)
class ContactImpulse:
    normal_impulse: float
    friction_impulse: float
    approach_speed: float
    dissipated_energy: float


def effective_inverse_mass(contact, axis):
    first = contact.first
    second = contact.second

    ra = contact.point - first.position
    rb = contact.point - second.position

    return (
        first.inverse_mass
        + second.inverse_mass
        + ra.cross(axis) ** 2 * first.inverse_inertia
        + rb.cross(axis) ** 2 * second.inverse_inertia
    )


def relative_velocity(contact):
    return contact.second.velocity_at(contact.point) - contact.first.velocity_at(
        contact.point
    )


def apply_pair_impulse(contact, impulse):
    contact.first.apply_impulse(
        -impulse,
        contact.point,
    )

    contact.second.apply_impulse(
        impulse,
        contact.point,
    )


def resolve_contact(contact, *, restitution_threshold=0.0):
    if not isfinite(restitution_threshold) or restitution_threshold < 0:
        raise ValueError("Invalid restitution threshold")
    first = contact.first
    second = contact.second

    normal = contact.normal

    velocity = relative_velocity(contact)

    normal_speed = velocity.dot(normal)

    if normal_speed >= 0:
        return ContactImpulse(0.0, 0.0, 0.0, 0.0)

    denominator = effective_inverse_mass(
        contact,
        normal,
    )

    if denominator <= 0:
        return ContactImpulse(0.0, 0.0, 0.0, 0.0)

    before = first.kinetic_energy + second.kinetic_energy

    restitution = (
        0.0
        if -normal_speed < restitution_threshold
        else min(first.restitution, second.restitution)
    )

    magnitude = -(1 + restitution) * normal_speed / denominator

    apply_pair_impulse(
        contact,
        normal * magnitude,
    )

    velocity = relative_velocity(contact)

    tangent = velocity - normal * velocity.dot(normal)

    friction_magnitude = 0.0

    if tangent.length > 1e-8:
        tangent = tangent.normalized()

        tangent_mass = effective_inverse_mass(
            contact,
            tangent,
        )

        if tangent_mass > 0:
            desired = -velocity.dot(tangent) / tangent_mass

            friction = sqrt(first.friction * second.friction)

            maximum = friction * magnitude

            friction_magnitude = max(
                -maximum,
                min(maximum, desired),
            )

            apply_pair_impulse(
                contact,
                tangent * friction_magnitude,
            )

    after = first.kinetic_energy + second.kinetic_energy

    return ContactImpulse(
        normal_impulse=magnitude,
        friction_impulse=friction_magnitude,
        approach_speed=-normal_speed,
        dissipated_energy=max(0.0, before - after),
    )


def correct_penetration(
    contact,
    percentage=0.8,
    slop=0.01,
):
    if not isfinite(percentage) or not 0 <= percentage <= 1:
        raise ValueError("Invalid correction percentage")

    if not isfinite(slop) or slop < 0:
        raise ValueError("Invalid penetration slop")

    first = contact.first
    second = contact.second

    total = first.inverse_mass + second.inverse_mass

    if total == 0:
        return

    magnitude = max(0.0, contact.penetration - slop) * percentage / total

    correction = contact.normal * magnitude

    first.position = first.position - correction * first.inverse_mass

    second.position = second.position + correction * second.inverse_mass
