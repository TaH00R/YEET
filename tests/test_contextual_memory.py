from dataclasses import replace
from random import Random

import pytest

from yeet.planning.contextual_memory import (
    ContextualShotMemory,
    MemoryConfig,
    SceneObject,
    SceneObjectKind,
    SceneState,
    ShotAction,
    ShotExperience,
    ShotFeedback,
    ShotOutcome,
    action_similarity,
    angular_distance,
    compare_states,
    evaluate_reward,
    object_similarity,
    relative_object,
    state_fingerprint,
)
from yeet.world.geometry import Point


def pig(x=400, y=100, variant="medium"):
    return SceneObject(
        kind=SceneObjectKind.PIG,
        variant=variant,
        position=Point(x, y),
        width=25.0,
        height=25.0,
    )


def block(
    x=350,
    y=120,
    material="stone",
    width=20.0,
    height=80.0,
):
    return SceneObject(
        kind=SceneObjectKind.BLOCK,
        variant=material,
        position=Point(x, y),
        width=width,
        height=height,
    )


def scene(
    objects=None,
    level="004",
    birds=4,
    bird_type="yellow",
):
    if objects is None:
        objects = (pig(), block())

    return SceneState(
        level_id=level,
        loaded_bird=bird_type,
        available_birds=birds,
        objects=tuple(objects),
    )


def action(
    distance=60.0,
    angle=45.0,
    bird_type="yellow",
):
    return ShotAction(
        distance=distance,
        angle=angle,
        bird_type=bird_type,
    )


def experience(
    event_id="shot-1",
    before=None,
    shot=None,
    feedback=None,
):
    return ShotExperience(
        event_id=event_id,
        before=before if before is not None else scene(),
        action=shot if shot is not None else action(),
        feedback=(feedback if feedback is not None else ShotFeedback()),
    )


def test_relative_coordinates():
    obj = relative_object(
        SceneObjectKind.PIG,
        "medium",
        Point(500, 300),
        30,
        30,
        Point(100, 200),
    )

    assert obj.position == Point(400, 100)


@pytest.mark.parametrize("scale", [0.5, 1.0, 1.5, 2.0])
def test_scale_normalization(scale):
    obj = relative_object(
        SceneObjectKind.PIG,
        "medium",
        Point(100 + 400 * scale, 200 + 100 * scale),
        25 * scale,
        25 * scale,
        Point(100, 200),
        scale,
    )

    assert obj == pig()


def test_fingerprint_deterministic():
    assert state_fingerprint(scene()) == state_fingerprint(scene())


def test_fingerprint_order_independent():
    first = scene()

    second = scene(reversed(first.objects))

    assert state_fingerprint(first) == state_fingerprint(second)


def test_fingerprint_changes_after_destruction():
    assert state_fingerprint(scene()) != state_fingerprint(scene([pig()]))


def test_fingerprint_changes_with_inventory():
    assert state_fingerprint(scene(birds=4)) != state_fingerprint(scene(birds=3))


def test_identical_objects():
    assert object_similarity(pig(), pig()) == 1.0


def test_material_mismatch():
    assert (
        object_similarity(
            block(material="wood"),
            block(material="stone"),
        )
        == 0.0
    )


def test_category_mismatch():
    assert object_similarity(pig(), block()) == 0.0


def test_position_gate():
    assert (
        object_similarity(
            pig(x=100),
            pig(x=500),
        )
        == 0.0
    )


def test_size_gate():
    assert (
        object_similarity(
            block(width=20),
            block(width=100),
        )
        == 0.0
    )


@pytest.mark.parametrize(
    "offset",
    [0, 1, 2, 3, 4, 5, 6, 8, 10],
)
def test_position_similarity(offset):
    similarity = object_similarity(
        pig(),
        pig(x=400 + offset),
    )

    assert 0.0 < similarity <= 1.0


def test_identical_states():
    comparison = compare_states(scene(), scene())

    assert comparison.compatible
    assert comparison.complete
    assert comparison.similarity == 1.0
    assert comparison.weakest_match == 1.0


def test_empty_states():
    comparison = compare_states(
        scene([]),
        scene([]),
    )

    assert comparison.similarity == 1.0
    assert comparison.complete


def test_removed_block():
    comparison = compare_states(
        scene(),
        scene([pig()]),
    )

    assert not comparison.complete

    assert comparison.similarity == pytest.approx(0.6)


def test_removed_pig():
    comparison = compare_states(
        scene(),
        scene([block()]),
    )

    assert comparison.similarity == pytest.approx(0.4)

    assert not comparison.complete


def test_level_mismatch():
    result = compare_states(
        scene(level="004"),
        scene(level="005"),
    )

    assert not result.compatible
    assert result.similarity == 0.0


def test_bird_type_mismatch():
    result = compare_states(
        scene(bird_type="red"),
        scene(bird_type="yellow"),
    )

    assert not result.compatible


def test_inventory_mismatch():
    result = compare_states(
        scene(birds=4),
        scene(birds=3),
    )

    assert not result.compatible


def test_state_symmetry():
    first = scene()

    second = scene(
        [
            pig(x=403),
            block(x=348),
        ]
    )

    assert compare_states(first, second).similarity == pytest.approx(
        compare_states(second, first).similarity
    )


def test_angular_wraparound():
    assert angular_distance(359, 1) == pytest.approx(2.0)


def test_identical_actions():
    assert (
        action_similarity(
            action(),
            action(),
        )
        == 1.0
    )


def test_nearby_actions():
    similarity = action_similarity(
        action(),
        action(distance=61, angle=46),
    )

    assert 0.0 < similarity < 1.0


def test_distant_action():
    assert (
        action_similarity(
            action(),
            action(distance=80),
        )
        == 0.0
    )


def test_distant_angle():
    assert (
        action_similarity(
            action(),
            action(angle=60),
        )
        == 0.0
    )


def test_action_bird_mismatch():
    assert (
        action_similarity(
            action(),
            action(bird_type="red"),
        )
        == 0.0
    )


def test_ability_mismatch():
    assert (
        action_similarity(
            action(),
            replace(
                action(),
                ability_fraction=0.5,
            ),
        )
        == 0.0
    )


def test_no_progress_reward():
    feedback = ShotFeedback()

    assert feedback.ineffective

    assert evaluate_reward(feedback) == pytest.approx(-0.5)


def test_pig_elimination_reward():
    feedback = ShotFeedback(
        pigs_eliminated=1,
    )

    assert not feedback.ineffective

    assert evaluate_reward(feedback) == pytest.approx(3.5)


def test_structural_damage_reward():
    feedback = ShotFeedback(
        structural_damage=0.5,
    )

    assert not feedback.ineffective

    assert evaluate_reward(feedback) == pytest.approx(0.25)


def test_score_reward():
    feedback = ShotFeedback(
        score_delta=5000,
    )

    assert evaluate_reward(feedback) == pytest.approx(1.5)


@pytest.mark.parametrize(
    "stars,expected",
    [(1, 0.5), (2, 2.5), (3, 9.5)],
)
def test_terminal_reward(stars, expected):
    feedback = ShotFeedback(
        outcome=ShotOutcome.VICTORY,
        stars=stars,
    )

    assert evaluate_reward(feedback) == pytest.approx(expected)


def test_defeat_reward():
    feedback = ShotFeedback(
        outcome=ShotOutcome.DEFEAT,
    )

    assert evaluate_reward(feedback) == pytest.approx(-5.5)


def test_unknown_reward():
    assert evaluate_reward(ShotFeedback(outcome=ShotOutcome.UNKNOWN)) is None


def test_unverified_reward():
    assert evaluate_reward(ShotFeedback(verified=False)) is None


def test_empty_memory():
    result = ContextualShotMemory().assess(
        scene(),
        action(),
    )

    assert result.support == 0
    assert result.expected_reward is None
    assert result.repeat_penalty == 0.0


def test_record_experience():
    memory = ContextualShotMemory()

    assert memory.record(experience())
    assert len(memory) == 1


def test_duplicate_event():
    memory = ContextualShotMemory()

    record = experience()

    assert memory.record(record)
    assert not memory.record(record)
    assert len(memory) == 1


def test_conflicting_event():
    memory = ContextualShotMemory()

    memory.record(experience())

    with pytest.raises(ValueError):
        memory.record(experience(feedback=ShotFeedback(pigs_eliminated=1)))


def test_unverified_experience_ignored():
    memory = ContextualShotMemory()

    assert not memory.record(experience(feedback=ShotFeedback(verified=False)))

    assert len(memory) == 0


def test_no_launch_experience_ignored():
    memory = ContextualShotMemory()

    assert not memory.record(experience(feedback=ShotFeedback(birds_consumed=0)))


def test_failure_penalty():
    memory = ContextualShotMemory()
    memory.record(experience())

    result = memory.assess(
        scene(),
        action(),
    )

    assert result.support == 1
    assert result.failures == 1

    assert result.repeat_penalty == pytest.approx(2.0)


@pytest.mark.parametrize("count", range(1, 11))
def test_repeat_failure_penalty(count):
    memory = ContextualShotMemory()

    for i in range(count):
        memory.record(experience(event_id=f"shot-{i}"))

    result = memory.assess(
        scene(),
        action(),
    )

    assert result.failures == count

    assert result.repeat_penalty == pytest.approx(min(6.0, 2.0 * count))


def test_success_reduces_failure_penalty():
    memory = ContextualShotMemory()

    memory.record(experience(event_id="failure"))

    memory.record(
        experience(
            event_id="success",
            feedback=ShotFeedback(pigs_eliminated=1),
        )
    )

    result = memory.assess(
        scene(),
        action(),
    )

    assert result.support == 2

    assert result.repeat_penalty == pytest.approx(1.0)

    assert result.expected_reward == pytest.approx(1.5)


def test_success_only():
    memory = ContextualShotMemory()

    memory.record(
        experience(
            feedback=ShotFeedback(pigs_eliminated=2),
        )
    )

    result = memory.assess(
        scene(),
        action(),
    )

    assert result.repeat_penalty == 0.0
    assert result.expected_reward == 7.5


def test_failure_not_transferred_after_wall_removed():
    memory = ContextualShotMemory()
    memory.record(experience())

    result = memory.assess(
        scene([pig()]),
        action(),
    )

    assert result.repeat_penalty == 0.0
    assert result.support == 0


def test_failure_not_transferred_to_other_level():
    memory = ContextualShotMemory()
    memory.record(experience())

    result = memory.assess(
        scene(level="005"),
        action(),
    )

    assert result.support == 0


def test_failure_not_transferred_to_other_inventory():
    memory = ContextualShotMemory()
    memory.record(experience())

    result = memory.assess(
        scene(birds=3),
        action(),
    )

    assert result.support == 0


def test_failure_not_transferred_to_other_action():
    memory = ContextualShotMemory()
    memory.record(experience())

    result = memory.assess(
        scene(),
        action(angle=75),
    )

    assert result.support == 0


def test_small_detection_jitter():
    memory = ContextualShotMemory()
    memory.record(experience())

    result = memory.assess(
        scene(
            [
                pig(x=401, y=101),
                block(x=351, y=121),
            ]
        ),
        action(),
    )

    assert result.support == 1
    assert result.repeat_penalty > 1.9


def test_single_critical_block_removed():
    memory = ContextualShotMemory()

    blocks = [block(x=100 + i * 50) for i in range(50)]

    before = scene(
        [
            pig(),
            *blocks,
        ]
    )

    memory.record(experience(before=before))

    after = scene(
        [
            pig(),
            *blocks[1:],
        ]
    )

    comparison = compare_states(before, after)

    assert comparison.similarity > 0.98
    assert not comparison.complete

    assert memory.assess(after, action()).repeat_penalty == 0.0


def test_weak_object_match_blocks_failure_transfer():
    memory = ContextualShotMemory()

    blocks = [block(x=100 + i * 60) for i in range(20)]

    memory.record(
        experience(
            before=scene(
                [
                    pig(),
                    *blocks,
                ]
            )
        )
    )

    changed = [
        block(x=120),
        *blocks[1:],
    ]

    result = memory.assess(
        scene([pig(), *changed]),
        action(),
    )

    assert result.repeat_penalty == 0.0


def test_bounded_memory():
    memory = ContextualShotMemory(MemoryConfig(maximum_records=3))

    for i in range(10):
        memory.record(experience(event_id=f"shot-{i}"))

    assert len(memory) == 3

    assert [item.event_id for item in memory.records] == ["shot-7", "shot-8", "shot-9"]


def test_eviction_updates_index():
    memory = ContextualShotMemory(MemoryConfig(maximum_records=1))

    memory.record(
        experience(
            event_id="first",
            before=scene(level="004"),
        )
    )

    memory.record(
        experience(
            event_id="second",
            before=scene(level="005"),
        )
    )

    assert (
        memory.assess(
            scene(level="004"),
            action(),
        ).support
        == 0
    )

    assert (
        memory.assess(
            scene(level="005"),
            action(),
        ).support
        == 1
    )


def test_clear():
    memory = ContextualShotMemory()
    memory.record(experience())
    memory.clear()

    assert len(memory) == 0

    assert (
        memory.assess(
            scene(),
            action(),
        ).support
        == 0
    )


def test_serialization_roundtrip(tmp_path):
    path = tmp_path / "memory.json"

    memory = ContextualShotMemory()

    memory.record(experience(event_id="first"))

    memory.record(
        experience(
            event_id="second",
            feedback=ShotFeedback(
                pigs_eliminated=1,
                score_delta=5000,
            ),
        )
    )

    memory.save(path)

    recovered = ContextualShotMemory()

    assert recovered.load(path) == 2
    assert recovered.records == memory.records

    assert recovered.assess(
        scene(),
        action(),
    ) == memory.assess(
        scene(),
        action(),
    )


def test_corrupt_load_preserves_memory(tmp_path):
    path = tmp_path / "memory.json"

    path.write_text(
        '{"schema_version":99}',
        encoding="utf-8",
    )

    memory = ContextualShotMemory()
    memory.record(experience())

    with pytest.raises(ValueError):
        memory.load(path)

    assert len(memory) == 1


@pytest.mark.parametrize("seed", range(20))
def test_randomized_object_order(seed):
    rng = Random(seed)

    objects = [pig(x=100 + i * 80) for i in range(5)] + [
        block(x=100 + i * 60) for i in range(10)
    ]

    first = scene(objects)

    rng.shuffle(objects)

    second = scene(objects)

    assert state_fingerprint(first) == state_fingerprint(second)

    assert compare_states(first, second).similarity == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantization": 0},
        {"position_sigma": -1},
        {"maximum_records": 0},
        {"distance_tolerance": 0},
        {"angle_tolerance": -1},
        {"failure_penalty": -1},
        {"maximum_penalty": -1},
        {"minimum_state_similarity": 2},
        {"maximum_size_ratio": 1},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        MemoryConfig(**kwargs)
