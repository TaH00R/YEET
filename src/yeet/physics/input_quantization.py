from collections.abc import Callable
from dataclasses import dataclass

from yeet.physics.launch_model import LaunchModel
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.world.geometry import Point

DeliverPullback = Callable[[Point], Point]


@dataclass(frozen=True, slots=True)
class DeliveredLaunchModel:
    model: LaunchModel
    deliver: DeliverPullback

    @property
    def saturation_distance(self) -> float | None:
        return self.model.saturation_distance

    def predict(self, pullback: Point) -> Point:
        return self.model.predict(self.deliver(pullback))


@dataclass(frozen=True, slots=True)
class DeliveredPositionModel:
    model: LaunchPositionModel
    deliver: DeliverPullback

    @property
    def saturation_distance(self) -> float:
        return self.model.saturation_distance

    def predict(self, pullback: Point) -> Point:
        return self.model.predict(self.deliver(pullback))
