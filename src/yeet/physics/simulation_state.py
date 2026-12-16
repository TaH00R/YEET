from dataclasses import dataclass

from yeet.physics.vector import Vec2


@dataclass(frozen=True, slots=True)
class BodySnapshot:
    identifier: int
    position: Vec2
    velocity: Vec2
    angle: float
    angular_velocity: float
    kinetic_energy: float
    static: bool

    @classmethod
    def from_body(cls, body):
        return cls(
            identifier=body.identifier,
            position=body.position,
            velocity=body.velocity,
            angle=body.angle,
            angular_velocity=body.angular_velocity,
            kinetic_energy=body.kinetic_energy,
            static=body.static,
        )


@dataclass(frozen=True, slots=True)
class CollisionEvent:
    first_id: int
    second_id: int
    time: float
    point: Vec2
    normal: Vec2
    approach_speed: float
    normal_impulse: float
    friction_impulse: float
    dissipated_energy: float


@dataclass(frozen=True, slots=True)
class SimulationSnapshot:
    time: float
    bodies: tuple[BodySnapshot, ...]
    kinetic_energy: float
    potential_energy: float

    @property
    def total_energy(self):
        return self.kinetic_energy + self.potential_energy

    def body(self, identifier):
        for body in self.bodies:
            if body.identifier == identifier:
                return body

        raise KeyError(identifier)


@dataclass(frozen=True, slots=True)
class SimulationStep:
    time: float
    duration: float
    substeps: int
    candidate_pairs: int
    manifolds: int
    contact_points: int
    maximum_penetration: float
    substep_limit_reached: bool
    events: tuple[CollisionEvent, ...]


@dataclass(frozen=True, slots=True)
class SimulationResult:
    initial: SimulationSnapshot
    final: SimulationSnapshot
    steps: int
    substeps: int
    candidate_pairs: int
    manifolds: int
    maximum_penetration: float
    substep_limit_reached: bool
    events: tuple[CollisionEvent, ...]
