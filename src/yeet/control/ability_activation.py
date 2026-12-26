from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from yeet.control.timed_mouse import ReleaseEvent
from yeet.planning.ability_planner import AbilityLaunch
from yeet.planning.ability_search import SUPPORTED_ABILITIES
from yeet.world.abilities import (
    AbilityState,
    ActivationMode,
    BirdAbility,
)
from yeet.world.entities import Bird
from yeet.world.state import WorldPhase


class ActivationDecision(StrEnum):
    WAIT = "wait"
    WOULD_ACTIVATE = "would_activate"
    CANCELLED = "cancelled"
    CONSUMED = "consumed"


@dataclass(frozen=True, slots=True)
class ActivationPolicyConfig:
    timing_tolerance: float = 0.035
    maximum_observation_age: float = 0.080
    collision_margin: float = 0.030
    allow_early_activation: bool = False

    def __post_init__(self):
        for value in (
            self.timing_tolerance,
            self.maximum_observation_age,
            self.collision_margin,
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError("Invalid activation policy")


@dataclass(frozen=True, slots=True)
class ActivationIntent:
    shot_id: str
    bird_id: int
    ability: BirdAbility
    activation_time: float
    latest_activation_time: float

    def __post_init__(self):
        if not self.shot_id:
            raise ValueError("Missing shot ID")

        if type(self.bird_id) is not int or self.bird_id <= 0:
            raise ValueError("Invalid bird ID")

        if self.ability not in SUPPORTED_ABILITIES:
            raise ValueError("Unsupported activation ability")

        if not isfinite(self.activation_time):
            raise ValueError("Invalid activation time")

        if not isfinite(self.latest_activation_time):
            raise ValueError("Invalid activation deadline")

        if not (0 <= self.activation_time <= self.latest_activation_time):
            raise ValueError("Invalid activation window")


@dataclass(frozen=True, slots=True)
class ActivationObservation:
    shot_id: str
    bird_id: int | None
    captured_ns: int
    phase: WorldPhase
    ability_state: AbilityState
    focused: bool
    flight_confirmed: bool
    impact_detected: bool = False
    settled: bool = False


@dataclass(frozen=True, slots=True)
class ActivationResult:
    decision: ActivationDecision
    reason: str
    elapsed_seconds: float
    timing_error_ms: float


def create_activation_intent(
    shot_id: str,
    bird: Bird,
    launch: AbilityLaunch,
    *,
    profile_verified: bool = False,
    config: ActivationPolicyConfig | None = None,
) -> ActivationIntent | None:
    config = config or ActivationPolicyConfig()

    if not profile_verified:
        return None

    if not bird.is_loaded:
        return None

    if bird.ability_state != AbilityState.READY:
        return None

    if bird.ability.activation != ActivationMode.TAP:
        return None

    if bird.ability.ability not in SUPPORTED_ABILITIES:
        return None

    if bird.ability.ability != launch.search.ability:
        return None

    if not launch.search.uses_ability:
        return None

    activation = launch.activation_time

    if activation is None:
        return None

    latest = launch.search.baseline.evaluation.flight_time - config.collision_margin

    if activation > latest:
        return None

    return ActivationIntent(
        shot_id=shot_id,
        bird_id=bird.id,
        ability=bird.ability.ability,
        activation_time=activation,
        latest_activation_time=latest,
    )


class ActivationGate:
    def __init__(
        self,
        intent: ActivationIntent,
        release: ReleaseEvent,
        config: ActivationPolicyConfig | None = None,
    ):
        self.intent = intent
        self.release = release
        self.config = config or ActivationPolicyConfig()

        self.consumed = False
        self.cancel_reason: str | None = None
        self.last_timestamp: int | None = None

    def poll(
        self,
        now_ns: int,
        observation: ActivationObservation,
    ) -> ActivationResult:
        if type(now_ns) is not int or now_ns < 0:
            raise ValueError("Invalid current timestamp")

        elapsed = (now_ns - self.release.timestamp_ns) / 1e9

        timing_error = (elapsed - self.intent.activation_time) * 1000

        def result(
            decision: ActivationDecision,
            reason: str,
        ) -> ActivationResult:
            return ActivationResult(
                decision=decision,
                reason=reason,
                elapsed_seconds=elapsed,
                timing_error_ms=timing_error,
            )

        def cancel(reason: str) -> ActivationResult:
            self.cancel_reason = reason

            return result(
                ActivationDecision.CANCELLED,
                reason,
            )

        if self.cancel_reason is not None:
            return result(
                ActivationDecision.CANCELLED,
                self.cancel_reason,
            )

        if self.consumed:
            return result(
                ActivationDecision.CONSUMED,
                "already_consumed",
            )

        if self.last_timestamp is not None and now_ns < self.last_timestamp:
            return cancel("clock_regression")

        self.last_timestamp = now_ns

        uncertainty = self.release.uncertainty_ms / 1000

        if uncertainty >= self.config.timing_tolerance:
            return cancel("release_uncertainty")

        deadline = (
            min(
                self.intent.latest_activation_time,
                self.intent.activation_time + self.config.timing_tolerance,
            )
            - uncertainty
        )

        if elapsed > deadline:
            return cancel("activation_window_expired")

        if observation.shot_id != self.intent.shot_id:
            return cancel("shot_mismatch")

        if not observation.focused:
            return cancel("focus_lost")

        if observation.phase != WorldPhase.PLAYING:
            return cancel("game_not_playing")

        if observation.impact_detected or observation.settled:
            return cancel("flight_terminated")

        if observation.bird_id not in (
            None,
            self.intent.bird_id,
        ):
            return cancel("bird_mismatch")

        if observation.ability_state in (
            AbilityState.UNAVAILABLE,
            AbilityState.ACTIVATED,
            AbilityState.SPENT,
        ):
            return cancel("ability_unavailable")

        if observation.captured_ns > now_ns:
            return cancel("future_observation")

        if observation.captured_ns < self.release.completed_ns:
            return result(
                ActivationDecision.WAIT,
                "pre_release_observation",
            )

        age = (now_ns - observation.captured_ns) / 1e9

        if age > self.config.maximum_observation_age:
            return result(
                ActivationDecision.WAIT,
                "stale_observation",
            )

        earliest = self.intent.activation_time

        if self.config.allow_early_activation:
            earliest = max(
                0.0,
                earliest - (self.config.timing_tolerance - uncertainty),
            )

        if elapsed < earliest:
            return result(
                ActivationDecision.WAIT,
                "activation_not_due",
            )

        if not observation.flight_confirmed or observation.bird_id is None:
            return result(
                ActivationDecision.WAIT,
                "flight_unconfirmed",
            )

        if observation.ability_state != AbilityState.READY:
            return result(
                ActivationDecision.WAIT,
                "ability_not_ready",
            )

        self.consumed = True

        return result(
            ActivationDecision.WOULD_ACTIVATE,
            "activation_authorized",
        )
