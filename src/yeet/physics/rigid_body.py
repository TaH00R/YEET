from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite

from yeet.physics.vector import Vec2, angular_cross


class BodyShape(StrEnum):
    CIRCLE = "circle"
    RECTANGLE = "rectangle"


@dataclass(slots=True)
class RigidBody:
    identifier: int
    shape: BodyShape
    position: Vec2
    mass: float
    width: float
    height: float

    velocity: Vec2 = field(default_factory=Vec2)

    angle: float = 0.0
    angular_velocity: float = 0.0

    restitution: float = 0.2
    friction: float = 0.5
    static: bool = False

    def __post_init__(self):
        if type(self.identifier) is not int:
            raise ValueError("Invalid body identifier")

        if not isinstance(self.shape, BodyShape):
            raise TypeError("Invalid body shape")

        for value in (
            self.mass,
            self.width,
            self.height,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid body dimension")

        for value in (
            self.angle,
            self.angular_velocity,
        ):
            if not isfinite(value):
                raise ValueError("Invalid rotation")

        if not 0 <= self.restitution <= 1:
            raise ValueError("Invalid restitution")

        if not isfinite(self.friction) or self.friction < 0:
            raise ValueError("Invalid friction")

        if self.shape is BodyShape.CIRCLE and abs(self.width - self.height) > 1e-8:
            raise ValueError("Circle dimensions must match")

    @property
    def radius(self):
        if self.shape is not BodyShape.CIRCLE:
            raise ValueError("Body is not circular")

        return self.width / 2

    @property
    def inverse_mass(self):
        return 0.0 if self.static else 1.0 / self.mass

    @property
    def inertia(self):
        if self.shape is BodyShape.CIRCLE:
            return 0.5 * self.mass * self.radius**2

        return self.mass * (self.width**2 + self.height**2) / 12

    @property
    def inverse_inertia(self):
        return 0.0 if self.static else 1.0 / self.inertia

    @property
    def momentum(self):
        return self.velocity * self.mass

    @property
    def kinetic_energy(self):
        linear = 0.5 * self.mass * self.velocity.length_squared

        rotational = 0.5 * self.inertia * self.angular_velocity**2

        return linear + rotational

    def velocity_at(self, point):
        offset = point - self.position

        return self.velocity + angular_cross(
            self.angular_velocity,
            offset,
        )

    def apply_impulse(self, impulse, point):
        if self.static:
            return

        offset = point - self.position

        self.velocity = self.velocity + impulse * self.inverse_mass

        self.angular_velocity += offset.cross(impulse) * self.inverse_inertia

    def integrate(self, gravity, dt):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Invalid time step")

        if not isfinite(gravity) or gravity < 0:
            raise ValueError("Invalid gravity")

        if self.static:
            return

        self.position = (
            self.position + self.velocity * dt + Vec2(0, -0.5 * gravity * dt**2)
        )

        self.velocity = self.velocity + Vec2(0, -gravity * dt)

        self.angle += self.angular_velocity * dt
