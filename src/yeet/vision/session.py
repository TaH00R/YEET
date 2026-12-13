from collections.abc import Mapping

import numpy as np

from yeet.vision.detectors.slingshot import SlingshotDetection
from yeet.vision.perception import PerceptionEngine
from yeet.vision.slingshot_cache import (
    CacheDecision,
    SlingshotCache,
    SlingshotCacheConfig,
)
from yeet.world.abilities import BirdAbility, BirdSpecies
from yeet.world.state import WorldPhase, WorldState


class PerceptionSession:
    def __init__(
        self,
        engine: PerceptionEngine,
        cache_config: SlingshotCacheConfig | None = None,
    ) -> None:
        self.engine = engine
        self.cache = SlingshotCache(cache_config)

        self._last_frame_id: int | None = None
        self._last_timestamp: float | None = None
        self._last_decision: CacheDecision | None = None

    @property
    def last_decision(self) -> CacheDecision | None:
        return self._last_decision

    def invalidate(self) -> None:
        self.cache.invalidate()
        self._last_decision = None

    def reset(self) -> None:
        self.cache.reset()

        self._last_frame_id = None
        self._last_timestamp = None
        self._last_decision = None

    def analyze(
        self,
        image: np.ndarray,
        *,
        frame_id: int,
        timestamp: float,
        context: str,
        phase: WorldPhase = WorldPhase.UNKNOWN,
        score: int | None = None,
        high_score: int | None = None,
        standard_rules: bool = False,
        ability_overrides: Mapping[BirdSpecies, BirdAbility] | None = None,
    ) -> WorldState:
        if self._last_frame_id is not None and frame_id <= self._last_frame_id:
            raise ValueError("Frame IDs must increase")

        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("Timestamps must not decrease")

        decision = None
        known_slingshot = None

        if phase == WorldPhase.PLAYING:
            decision = self.cache.lookup(
                image,
                context=context,
                timestamp=timestamp,
            )

            known_slingshot = decision.detection

        else:
            self.invalidate()

        state = self.engine.analyze(
            image,
            frame_id=frame_id,
            timestamp=timestamp,
            phase=phase,
            score=score,
            high_score=high_score,
            known_slingshot=known_slingshot,
            standard_rules=standard_rules,
            ability_overrides=ability_overrides,
        )

        if phase == WorldPhase.PLAYING:
            if state.slingshot is None:
                self.cache.invalidate()

            elif not state.slingshot.reused:
                slingshot = state.slingshot

                detection = SlingshotDetection(
                    bbox=slingshot.bbox.as_tuple(),
                    anchor=slingshot.anchor.as_tuple(),
                    score=slingshot.score,
                    scale=slingshot.scale,
                    method=slingshot.method,
                )

                self.cache.store(
                    image,
                    detection,
                    context=context,
                    timestamp=timestamp,
                )

        self._last_frame_id = frame_id
        self._last_timestamp = timestamp
        self._last_decision = decision

        return state
