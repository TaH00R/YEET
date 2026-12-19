import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from math import exp, hypot, inf, isfinite, log
from pathlib import Path

from yeet.vision.assignment import solve_assignment
from yeet.world.geometry import Point


class SceneObjectKind(StrEnum):
    PIG = "pig"
    BLOCK = "block"


class ShotOutcome(StrEnum):
    ONGOING = "ongoing"
    VICTORY = "victory"
    DEFEAT = "defeat"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class MemoryConfig:
    quantization: float = 8.0
    position_sigma: float = 12.0
    maximum_position_distance: float = 40.0
    maximum_size_ratio: float = 2.0

    pig_weight: float = 0.6
    block_weight: float = 0.4

    minimum_state_similarity: float = 0.85
    failure_state_similarity: float = 0.92
    failure_object_similarity: float = 0.75

    distance_tolerance: float = 4.0
    angle_tolerance: float = 3.0

    failure_penalty: float = 2.0
    maximum_penalty: float = 6.0

    score_scale: float = 5000.0

    maximum_records: int = 4096

    def __post_init__(self) -> None:
        for value in (
            self.quantization,
            self.position_sigma,
            self.maximum_position_distance,
            self.distance_tolerance,
            self.angle_tolerance,
            self.score_scale,
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError("Invalid positive parameter")

        if not (isfinite(self.maximum_size_ratio) and self.maximum_size_ratio > 1.0):
            raise ValueError("Invalid size ratio")

        for value in (
            self.pig_weight,
            self.block_weight,
            self.minimum_state_similarity,
            self.failure_state_similarity,
            self.failure_object_similarity,
        ):
            if not isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("Invalid similarity parameter")

        if abs(self.pig_weight + self.block_weight - 1.0) > 1e-9:
            raise ValueError("Invalid similarity weights")

        if self.failure_state_similarity < self.minimum_state_similarity:
            raise ValueError("Invalid failure similarity")

        for value in (
            self.failure_penalty,
            self.maximum_penalty,
        ):
            if not isfinite(value) or value < 0.0:
                raise ValueError("Invalid penalty")

        if type(self.maximum_records) is not int:
            raise TypeError("Invalid capacity type")

        if self.maximum_records <= 0:
            raise ValueError("Invalid capacity")


DEFAULT_CONFIG = MemoryConfig()


@dataclass(frozen=True, slots=True)
class SceneObject:
    kind: SceneObjectKind
    variant: str
    position: Point
    width: float
    height: float

    def __post_init__(self) -> None:
        if not isinstance(self.kind, SceneObjectKind):
            raise TypeError("Invalid object kind")

        if not isinstance(self.variant, str):
            raise TypeError("Invalid object variant")

        if not self.variant:
            raise ValueError("Empty object variant")

        for value in (self.width, self.height):
            if not isfinite(value) or value <= 0.0:
                raise ValueError("Invalid object dimensions")

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True, slots=True)
class SceneState:
    level_id: str
    loaded_bird: str
    available_birds: int
    objects: tuple[SceneObject, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.level_id, str):
            raise TypeError("Invalid level identifier")

        if not isinstance(self.loaded_bird, str):
            raise TypeError("Invalid bird type")

        if not self.level_id or not self.loaded_bird:
            raise ValueError("Empty scene identifier")

        if type(self.available_birds) is not int:
            raise TypeError("Invalid bird count type")

        if self.available_birds < 0:
            raise ValueError("Invalid bird count")

        if not isinstance(self.objects, tuple):
            raise TypeError("Expected immutable object tuple")

        if any(not isinstance(obj, SceneObject) for obj in self.objects):
            raise TypeError("Invalid scene object")

    @property
    def pigs(self) -> tuple[SceneObject, ...]:
        return tuple(obj for obj in self.objects if obj.kind == SceneObjectKind.PIG)

    @property
    def blocks(self) -> tuple[SceneObject, ...]:
        return tuple(obj for obj in self.objects if obj.kind == SceneObjectKind.BLOCK)


def relative_object(
    kind: SceneObjectKind,
    variant: str,
    center: Point,
    width: float,
    height: float,
    anchor: Point,
    scale: float = 1.0,
) -> SceneObject:
    if not isfinite(scale) or scale <= 0.0:
        raise ValueError("Invalid coordinate scale")

    return SceneObject(
        kind=kind,
        variant=variant,
        position=Point(
            (center.x - anchor.x) / scale,
            (center.y - anchor.y) / scale,
        ),
        width=width / scale,
        height=height / scale,
    )


def state_fingerprint(
    state: SceneState,
    config: MemoryConfig = DEFAULT_CONFIG,
) -> str:
    q = config.quantization

    objects = sorted(
        (
            obj.kind.value,
            obj.variant,
            round(obj.position.x / q),
            round(obj.position.y / q),
            round(obj.width / q),
            round(obj.height / q),
        )
        for obj in state.objects
    )

    payload = json.dumps(
        [
            state.level_id,
            state.loaded_bird,
            state.available_birds,
            q,
            objects,
        ],
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.blake2b(
        payload,
        digest_size=16,
    ).hexdigest()


def object_similarity(
    first: SceneObject,
    second: SceneObject,
    config: MemoryConfig = DEFAULT_CONFIG,
) -> float:
    if first.kind != second.kind:
        return 0.0

    if first.variant != second.variant:
        return 0.0

    distance = hypot(
        first.position.x - second.position.x,
        first.position.y - second.position.y,
    )

    if distance > config.maximum_position_distance:
        return 0.0

    width_ratio = max(first.width, second.width) / min(first.width, second.width)

    height_ratio = max(first.height, second.height) / min(first.height, second.height)

    if (
        max(
            width_ratio,
            height_ratio,
        )
        > config.maximum_size_ratio
    ):
        return 0.0

    spatial = exp(-(distance * distance) / (2.0 * config.position_sigma**2))

    dimensions = exp(-log(width_ratio) - log(height_ratio))

    return spatial * dimensions


@dataclass(frozen=True, slots=True)
class CategorySimilarity:
    similarity: float
    weakest_match: float
    matched: int
    first_count: int
    second_count: int

    @property
    def complete(self) -> bool:
        return self.matched == self.first_count == self.second_count


def compare_category(
    first: Sequence[SceneObject],
    second: Sequence[SceneObject],
    config: MemoryConfig = DEFAULT_CONFIG,
) -> CategorySimilarity:
    count = max(len(first), len(second))

    if count == 0:
        return CategorySimilarity(1.0, 1.0, 0, 0, 0)

    if not first or not second:
        return CategorySimilarity(
            0.0,
            0.0,
            0,
            len(first),
            len(second),
        )

    similarities = [[object_similarity(a, b, config) for b in second] for a in first]

    costs = [
        [1.0 - value if value > 0.0 else inf for value in row] for row in similarities
    ]

    assignment = solve_assignment(costs)

    matched = [similarities[i][j] for i, j in assignment.pairs]

    complete = len(matched) == len(first) == len(second)

    return CategorySimilarity(
        similarity=sum(matched) / count,
        weakest_match=(min(matched) if complete and matched else 0.0),
        matched=len(matched),
        first_count=len(first),
        second_count=len(second),
    )


@dataclass(frozen=True, slots=True)
class StateSimilarity:
    similarity: float
    weakest_match: float
    compatible: bool
    complete: bool


def compatible_states(
    first: SceneState,
    second: SceneState,
) -> bool:
    return (
        first.level_id == second.level_id
        and first.loaded_bird == second.loaded_bird
        and first.available_birds == second.available_birds
    )


def compare_states(
    first: SceneState,
    second: SceneState,
    config: MemoryConfig = DEFAULT_CONFIG,
) -> StateSimilarity:
    if not compatible_states(first, second):
        return StateSimilarity(0.0, 0.0, False, False)

    pigs = compare_category(
        first.pigs,
        second.pigs,
        config,
    )

    blocks = compare_category(
        first.blocks,
        second.blocks,
        config,
    )

    similarity = (
        config.pig_weight * pigs.similarity + config.block_weight * blocks.similarity
    )

    return StateSimilarity(
        similarity=similarity,
        weakest_match=min(
            pigs.weakest_match,
            blocks.weakest_match,
        ),
        compatible=True,
        complete=pigs.complete and blocks.complete,
    )


@dataclass(frozen=True, slots=True)
class ShotAction:
    distance: float
    angle: float
    bird_type: str
    ability_fraction: float | None = None

    def __post_init__(self) -> None:
        if not (isfinite(self.distance) and self.distance > 0.0):
            raise ValueError("Invalid pullback distance")

        if not isfinite(self.angle):
            raise ValueError("Invalid pullback angle")

        if not isinstance(self.bird_type, str):
            raise TypeError("Invalid bird type")

        if not self.bird_type:
            raise ValueError("Empty bird type")

        if self.ability_fraction is not None and (
            not isfinite(self.ability_fraction)
            or not 0.0 <= self.ability_fraction <= 1.0
        ):
            raise ValueError("Invalid ability fraction")


def angular_distance(
    first: float,
    second: float,
) -> float:
    return abs((first - second + 180.0) % 360.0 - 180.0)


def action_similarity(
    first: ShotAction,
    second: ShotAction,
    config: MemoryConfig = DEFAULT_CONFIG,
) -> float:
    if first.bird_type != second.bird_type:
        return 0.0

    if first.ability_fraction != second.ability_fraction:
        return 0.0

    distance = abs(first.distance - second.distance) / config.distance_tolerance

    angle = (
        angular_distance(
            first.angle,
            second.angle,
        )
        / config.angle_tolerance
    )

    if distance > 1.0 or angle > 1.0:
        return 0.0

    return exp(-0.5 * (distance * distance + angle * angle))


@dataclass(frozen=True, slots=True)
class ShotFeedback:
    pigs_eliminated: int = 0
    structural_damage: float = 0.0
    score_delta: int = 0
    birds_consumed: int = 1

    outcome: ShotOutcome = ShotOutcome.ONGOING
    stars: int = 0
    verified: bool = True

    def __post_init__(self) -> None:
        for value in (
            self.pigs_eliminated,
            self.score_delta,
            self.birds_consumed,
            self.stars,
        ):
            if type(value) is not int:
                raise TypeError("Invalid feedback count")

            if value < 0:
                raise ValueError("Negative feedback count")

        if not (
            isfinite(self.structural_damage) and 0.0 <= self.structural_damage <= 1.0
        ):
            raise ValueError("Invalid structural damage")

        if not isinstance(self.outcome, ShotOutcome):
            raise TypeError("Invalid shot outcome")

        if type(self.verified) is not bool:
            raise TypeError("Invalid verification flag")

        if self.outcome == ShotOutcome.VICTORY:
            if self.stars not in (1, 2, 3):
                raise ValueError("Invalid victory stars")
        elif self.stars != 0:
            raise ValueError("Unexpected star count")

    @property
    def ineffective(self) -> bool:
        return (
            self.verified
            and self.outcome != ShotOutcome.UNKNOWN
            and self.outcome != ShotOutcome.VICTORY
            and self.birds_consumed > 0
            and self.pigs_eliminated == 0
            and self.structural_damage < 0.02
            and self.score_delta < 100
        )


def evaluate_reward(
    feedback: ShotFeedback,
    config: MemoryConfig = DEFAULT_CONFIG,
) -> float | None:
    if not feedback.verified or feedback.outcome == ShotOutcome.UNKNOWN:
        return None

    reward = (
        4.0 * feedback.pigs_eliminated
        + 1.5 * feedback.structural_damage
        + 2.0
        * min(
            1.0,
            feedback.score_delta / config.score_scale,
        )
        - 0.5 * feedback.birds_consumed
    )

    if feedback.outcome == ShotOutcome.VICTORY:
        reward += {
            1: 1.0,
            2: 3.0,
            3: 10.0,
        }[feedback.stars]

    elif feedback.outcome == ShotOutcome.DEFEAT:
        reward -= 5.0

    return reward


@dataclass(frozen=True, slots=True)
class ShotExperience:
    event_id: str
    before: SceneState
    action: ShotAction
    feedback: ShotFeedback
    after: SceneState | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.event_id, str):
            raise TypeError("Invalid event identifier")

        if not self.event_id.strip():
            raise ValueError("Empty event identifier")

        if self.action.bird_type != self.before.loaded_bird:
            raise ValueError("Action bird does not match state")

        if self.after is not None and self.before.level_id != self.after.level_id:
            raise ValueError("Experience crosses levels")


@dataclass(frozen=True, slots=True)
class ExperienceMatch:
    experience: ShotExperience
    state_similarity: float
    action_similarity: float
    weight: float
    reward: float
    failure: bool


@dataclass(frozen=True, slots=True)
class MemoryAssessment:
    matches: tuple[ExperienceMatch, ...]
    expected_reward: float | None
    failure_weight: float
    repeat_penalty: float

    @property
    def support(self) -> int:
        return len(self.matches)

    @property
    def failures(self) -> int:
        return sum(match.failure for match in self.matches)


def encode_state(state: SceneState) -> dict:
    return {
        "level_id": state.level_id,
        "loaded_bird": state.loaded_bird,
        "available_birds": state.available_birds,
        "objects": [
            {
                "kind": obj.kind.value,
                "variant": obj.variant,
                "x": obj.position.x,
                "y": obj.position.y,
                "width": obj.width,
                "height": obj.height,
            }
            for obj in state.objects
        ],
    }


def decode_state(data: dict) -> SceneState:
    return SceneState(
        level_id=data["level_id"],
        loaded_bird=data["loaded_bird"],
        available_birds=data["available_birds"],
        objects=tuple(
            SceneObject(
                kind=SceneObjectKind(obj["kind"]),
                variant=obj["variant"],
                position=Point(obj["x"], obj["y"]),
                width=obj["width"],
                height=obj["height"],
            )
            for obj in data["objects"]
        ),
    )


def encode_experience(
    experience: ShotExperience,
) -> dict:
    action = experience.action
    feedback = experience.feedback

    return {
        "event_id": experience.event_id,
        "before": encode_state(experience.before),
        "action": {
            "distance": action.distance,
            "angle": action.angle,
            "bird_type": action.bird_type,
            "ability_fraction": action.ability_fraction,
        },
        "feedback": {
            "pigs_eliminated": feedback.pigs_eliminated,
            "structural_damage": feedback.structural_damage,
            "score_delta": feedback.score_delta,
            "birds_consumed": feedback.birds_consumed,
            "outcome": feedback.outcome.value,
            "stars": feedback.stars,
            "verified": feedback.verified,
        },
        "after": (
            encode_state(experience.after) if experience.after is not None else None
        ),
    }


def decode_experience(data: dict) -> ShotExperience:
    feedback = dict(data["feedback"])

    feedback["outcome"] = ShotOutcome(feedback["outcome"])

    return ShotExperience(
        event_id=data["event_id"],
        before=decode_state(data["before"]),
        action=ShotAction(**data["action"]),
        feedback=ShotFeedback(**feedback),
        after=(decode_state(data["after"]) if data["after"] is not None else None),
    )


class ContextualShotMemory:
    def __init__(
        self,
        config: MemoryConfig = DEFAULT_CONFIG,
    ) -> None:
        self.config = config

        self._records: dict[str, ShotExperience] = {}

        self._index: dict[
            tuple[str, str, int],
            set[str],
        ] = {}

    @property
    def records(self) -> tuple[ShotExperience, ...]:
        return tuple(self._records.values())

    def __len__(self) -> int:
        return len(self._records)

    @staticmethod
    def _key(
        state: SceneState,
    ) -> tuple[str, str, int]:
        return (
            state.level_id,
            state.loaded_bird,
            state.available_birds,
        )

    def clear(self) -> None:
        self._records.clear()
        self._index.clear()

    def _evict_oldest(self) -> None:
        event_id = next(iter(self._records))

        experience = self._records.pop(event_id)

        key = self._key(experience.before)

        self._index[key].discard(event_id)

        if not self._index[key]:
            del self._index[key]

    def record(
        self,
        experience: ShotExperience,
    ) -> bool:
        previous = self._records.get(experience.event_id)

        if previous is not None:
            if previous != experience:
                raise ValueError("Conflicting experience identifier")

            return False

        if (
            evaluate_reward(
                experience.feedback,
                self.config,
            )
            is None
        ):
            return False

        if experience.feedback.birds_consumed == 0:
            return False

        key = self._key(experience.before)

        self._records[experience.event_id] = experience

        self._index.setdefault(
            key,
            set(),
        ).add(experience.event_id)

        while len(self._records) > self.config.maximum_records:
            self._evict_oldest()

        return True

    def assess(
        self,
        state: SceneState,
        action: ShotAction,
    ) -> MemoryAssessment:
        return self._assess_cached(state, action, {})

    def assess_many(
        self,
        state: SceneState,
        actions: Sequence[ShotAction],
    ) -> tuple[MemoryAssessment, ...]:
        comparisons: dict[SceneState, StateSimilarity] = {}
        return tuple(
            self._assess_cached(state, action, comparisons) for action in actions
        )

    def _assess_cached(
        self,
        state: SceneState,
        action: ShotAction,
        comparisons: dict[SceneState, StateSimilarity],
    ) -> MemoryAssessment:
        key = self._key(state)

        matches = []

        for event_id in sorted(self._index.get(key, ())):
            experience = self._records[event_id]

            similarity_action = action_similarity(
                action,
                experience.action,
                self.config,
            )

            if similarity_action == 0.0:
                continue

            comparison = comparisons.get(experience.before)

            if comparison is None:
                comparison = compare_states(state, experience.before, self.config)
                comparisons[experience.before] = comparison

            if comparison.similarity < self.config.minimum_state_similarity:
                continue

            ineffective = experience.feedback.ineffective

            strict_failure_match = (
                comparison.complete
                and comparison.similarity >= self.config.failure_state_similarity
                and comparison.weakest_match >= self.config.failure_object_similarity
            )

            if ineffective and not strict_failure_match:
                continue

            reward = evaluate_reward(
                experience.feedback,
                self.config,
            )

            if reward is None:
                continue

            weight = comparison.similarity * similarity_action

            matches.append(
                ExperienceMatch(
                    experience=experience,
                    state_similarity=comparison.similarity,
                    action_similarity=similarity_action,
                    weight=weight,
                    reward=reward,
                    failure=ineffective,
                )
            )

        total_weight = sum(match.weight for match in matches)

        failure_weight = sum(match.weight for match in matches if match.failure)

        expected_reward = (
            sum(match.weight * match.reward for match in matches) / total_weight
            if total_weight > 0.0
            else None
        )

        failure_ratio = failure_weight / total_weight if total_weight > 0.0 else 0.0

        penalty = min(
            self.config.maximum_penalty,
            self.config.failure_penalty * failure_weight * failure_ratio,
        )

        return MemoryAssessment(
            matches=tuple(matches),
            expected_reward=expected_reward,
            failure_weight=failure_weight,
            repeat_penalty=penalty,
        )

    def save(self, path: Path) -> None:
        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {
            "schema_version": 1,
            "experiences": [
                encode_experience(experience) for experience in self.records
            ],
        }

        temporary = path.with_name(path.name + ".tmp")

        temporary.write_text(
            json.dumps(
                payload,
                separators=(",", ":"),
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        temporary.replace(path)

    def load(self, path: Path) -> int:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))

        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported memory schema")

        replacement = ContextualShotMemory(self.config)

        for item in payload["experiences"]:
            replacement.record(decode_experience(item))

        self._records = replacement._records
        self._index = replacement._index

        return len(self)
