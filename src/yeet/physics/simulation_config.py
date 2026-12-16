from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    gravity: float = 233.456866
    timestep: float = 1 / 120
    velocity_iterations: int = 8
    position_iterations: int = 2
    restitution_threshold: float = 15.0
    correction_percentage: float = 0.8
    penetration_slop: float = 0.05
    adaptive_substeps: bool = True
    max_substeps: int = 32
    travel_fraction: float = 0.25
    event_impulse_threshold: float = 10.0

    def __post_init__(self):
        for value in (self.timestep, self.travel_fraction):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid simulation parameter")

        for value in (
            self.gravity,
            self.restitution_threshold,
            self.penetration_slop,
            self.event_impulse_threshold,
        ):
            if not isfinite(value) or value < 0:
                raise ValueError("Invalid simulation parameter")

        for value in (
            self.velocity_iterations,
            self.position_iterations,
            self.max_substeps,
        ):
            if type(value) is not int or value < 1:
                raise ValueError("Invalid iteration count")

        if not 0 < self.correction_percentage <= 1:
            raise ValueError("Invalid correction percentage")

        if self.travel_fraction > 1:
            raise ValueError("Invalid travel fraction")
