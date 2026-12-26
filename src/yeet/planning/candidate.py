from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class ShotCandidate:
    candidate_id: int
    pullback_distance: float
    pullback_angle: float
    projectile_mass: float
    impact_speed: float
    flight_time: float
    target_id: int | None
    grazing: bool = False
    breach_cost: float | None = None

    def __post_init__(self):
        for value in (
            self.pullback_distance,
            self.impact_speed,
            self.flight_time,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid shot parameter")

        if not isfinite(self.pullback_angle):
            raise ValueError("Invalid pullback angle")

        if not isfinite(self.projectile_mass) or self.projectile_mass <= 0:
            raise ValueError("Invalid projectile mass")

    @property
    def kinetic_energy(self) -> float:
        return 0.5 * self.projectile_mass * self.impact_speed**2

    @property
    def momentum(self) -> float:
        return self.projectile_mass * self.impact_speed

    @property
    def has_target(self) -> bool:
        return self.target_id is not None
