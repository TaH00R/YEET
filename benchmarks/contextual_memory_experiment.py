from dataclasses import replace
from pathlib import Path
from random import Random
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from yeet.planning.contextual_memory import (
    ContextualShotMemory,
    SceneObject,
    SceneObjectKind,
    SceneState,
    ShotAction,
    ShotExperience,
    ShotFeedback,
    compare_states,
    state_fingerprint,
)
from yeet.world.geometry import Point


def create_state(
    block_count=10,
    level="004",
    birds=4,
):
    pigs = [
        SceneObject(
            kind=SceneObjectKind.PIG,
            variant="medium",
            position=Point(
                400 + i * 100,
                150,
            ),
            width=25.0,
            height=25.0,
        )
        for i in range(3)
    ]

    blocks = [
        SceneObject(
            kind=SceneObjectKind.BLOCK,
            variant="stone",
            position=Point(
                300 + (i % 10) * 60,
                100 + (i // 10) * 100,
            ),
            width=20.0,
            height=80.0,
        )
        for i in range(block_count)
    ]

    return SceneState(
        level_id=level,
        loaded_bird="yellow",
        available_birds=birds,
        objects=tuple(pigs + blocks),
    )


def jitter_state(
    state,
    jitter,
    rng,
):
    objects = [
        replace(
            obj,
            position=Point(
                obj.position.x + rng.randint(-jitter, jitter),
                obj.position.y + rng.randint(-jitter, jitter),
            ),
        )
        for obj in state.objects
    ]

    rng.shuffle(objects)

    return replace(
        state,
        objects=tuple(objects),
    )


def create_action(
    distance=60.0,
    angle=45.0,
):
    return ShotAction(
        distance=distance,
        angle=angle,
        bird_type="yellow",
    )


def create_experience(
    event_id,
    state,
    action,
    feedback=None,
):
    return ShotExperience(
        event_id=event_id,
        before=state,
        action=action,
        feedback=(feedback if feedback is not None else ShotFeedback()),
    )


def noise_experiment(
    trials=50,
    seed=42,
):
    rng = Random(seed)

    state = create_state()
    action = create_action()

    memory = ContextualShotMemory()

    memory.record(
        create_experience(
            "initial-failure",
            state,
            action,
        )
    )

    fingerprint = state_fingerprint(state)

    for jitter in (
        0,
        1,
        2,
        3,
        5,
        8,
        10,
        15,
        20,
    ):
        exact = 0
        recovered = 0
        similarities = []
        penalties = []

        for _ in range(trials):
            observed = jitter_state(
                state,
                jitter,
                rng,
            )

            exact += state_fingerprint(observed) == fingerprint

            comparison = compare_states(
                state,
                observed,
            )

            assessment = memory.assess(
                observed,
                action,
            )

            recovered += assessment.repeat_penalty > 0.0

            similarities.append(comparison.similarity)

            penalties.append(assessment.repeat_penalty)

        print(
            f"Jitter: +/- {jitter:2d} px | "
            f"Exact fingerprint: {exact / trials:7.2%} | "
            f"Failure recall: {recovered / trials:7.2%} | "
            f"Mean similarity: {mean(similarities):.4f} | "
            f"Mean penalty: {mean(penalties):.4f}"
        )

    print()


def structural_experiment():
    state = create_state(block_count=50)

    action = create_action()

    memory = ContextualShotMemory()

    memory.record(
        create_experience(
            "failed-shot",
            state,
            action,
        )
    )

    for removed in (
        0,
        1,
        2,
        5,
        10,
        25,
        50,
    ):
        changed = replace(
            state,
            objects=(state.pigs + state.blocks[removed:]),
        )

        comparison = compare_states(
            state,
            changed,
        )

        assessment = memory.assess(
            changed,
            action,
        )

        print(
            f"Removed blocks: {removed:2d} | "
            f"Similarity: {comparison.similarity:.4f} | "
            f"Complete match: {comparison.complete!s:5s} | "
            f"Repeat penalty: "
            f"{assessment.repeat_penalty:.4f}"
        )

        if removed:
            assert assessment.repeat_penalty == 0.0

    print()


def repeated_failure_experiment():
    state = create_state()
    action = create_action()

    memory = ContextualShotMemory()

    for i in range(10):
        memory.record(
            create_experience(
                f"failure-{i}",
                state,
                action,
            )
        )

        assessment = memory.assess(
            state,
            action,
        )

        print(
            f"Failures: {i + 1:2d} | "
            f"Support: {assessment.support:2d} | "
            f"Expected reward: "
            f"{assessment.expected_reward:.4f} | "
            f"Repeat penalty: "
            f"{assessment.repeat_penalty:.4f}"
        )

    for i in range(5):
        memory.record(
            create_experience(
                f"success-{i}",
                state,
                action,
                ShotFeedback(
                    pigs_eliminated=1,
                    score_delta=5000,
                ),
            )
        )

        assessment = memory.assess(
            state,
            action,
        )

        print(
            f"Successful observations: {i + 1} | "
            f"Expected reward: "
            f"{assessment.expected_reward:.4f} | "
            f"Repeat penalty: "
            f"{assessment.repeat_penalty:.4f}"
        )

    print()


def context_switch_experiment():
    state = create_state()

    action = create_action()

    memory = ContextualShotMemory()

    memory.record(
        create_experience(
            "failed-shot",
            state,
            action,
        )
    )

    scenarios = (
        ("Original state", state, action),
        (
            "Another level",
            replace(state, level_id="005"),
            action,
        ),
        (
            "Different bird count",
            replace(state, available_birds=3),
            action,
        ),
        (
            "Wall removed",
            replace(
                state,
                objects=(state.pigs + state.blocks[1:]),
            ),
            action,
        ),
        (
            "Different trajectory",
            state,
            create_action(angle=70),
        ),
        (
            "Nearby trajectory",
            state,
            create_action(angle=46),
        ),
    )

    for label, current, shot in scenarios:
        assessment = memory.assess(
            current,
            shot,
        )

        print(
            f"{label:24s} | "
            f"Matches: {assessment.support:2d} | "
            f"Penalty: {assessment.repeat_penalty:.4f}"
        )

    print()


def strategy_experiment(use_memory):
    state = create_state()

    candidates = [
        (create_action(angle=35), 10.0),
        (create_action(angle=45), 9.0),
        (create_action(angle=55), 8.0),
        (create_action(angle=65), 7.0),
    ]

    memory = ContextualShotMemory()

    attempts = 0
    ineffective = 0
    solved = False

    for i in range(10):
        ranked = []

        for action, base in candidates:
            assessment = memory.assess(
                state,
                action,
            )

            penalty = assessment.repeat_penalty if use_memory else 0.0

            ranked.append((base - penalty, action))

        _, selected = max(
            ranked,
            key=lambda item: item[0],
        )

        attempts += 1

        success = selected.angle == 65.0

        feedback = (
            ShotFeedback(
                pigs_eliminated=3,
                structural_damage=0.8,
                score_delta=20000,
            )
            if success
            else ShotFeedback()
        )

        if use_memory:
            memory.record(
                create_experience(
                    f"attempt-{i}",
                    state,
                    selected,
                    feedback,
                )
            )

        print(
            f"Attempt {attempts:2d} | "
            f"Angle: {selected.angle:5.1f} | "
            f"Result: "
            f"{'success' if success else 'ineffective'}"
        )

        if success:
            solved = True
            break

        ineffective += 1

    print(f"Memory enabled: {use_memory}")
    print(f"Attempts: {attempts}")
    print(f"Ineffective shots: {ineffective}")
    print(f"Successful trajectory found: {solved}")
    print()

    return solved


def persistence_experiment():
    state = create_state()
    memory = ContextualShotMemory()

    for i in range(100):
        memory.record(
            create_experience(
                f"shot-{i}",
                state,
                create_action(angle=30 + i * 0.5),
            )
        )

    with TemporaryDirectory() as directory:
        path = Path(directory) / "memory.json"

        start = perf_counter_ns()
        memory.save(path)

        save_ms = (perf_counter_ns() - start) / 1e6

        recovered = ContextualShotMemory()

        start = perf_counter_ns()
        recovered.load(path)

        load_ms = (perf_counter_ns() - start) / 1e6

        assert memory.records == recovered.records

        print(f"Saved experiences: {len(memory)}")
        print(f"Recovered experiences: {len(recovered)}")
        print(f"File size: {path.stat().st_size:,} bytes")
        print(f"Save latency: {save_ms:.4f} ms")
        print(f"Load latency: {load_ms:.4f} ms")
        print("Roundtrip correct: True")

    print()


def performance_experiment(
    records=100,
    blocks=10,
    repetitions=20,
):
    memory = ContextualShotMemory()

    state = create_state(block_count=blocks)

    action = create_action()

    for i in range(records):
        memory.record(
            create_experience(
                f"record-{i}",
                state,
                action,
            )
        )

    timings = []

    for _ in range(repetitions):
        start = perf_counter_ns()

        assessment = memory.assess(
            state,
            action,
        )

        timings.append((perf_counter_ns() - start) / 1e6)

    print(
        f"Records: {records:4d} | "
        f"Objects: {len(state.objects):3d} | "
        f"Matches: {assessment.support:4d} | "
        f"Median assessment: {median(timings):.4f} ms"
    )


def main():
    print("========== SCENE NOISE ==========")
    noise_experiment()

    print("========== STRUCTURAL CHANGE ==========")
    structural_experiment()

    print("========== REPEATED FAILURE ==========")
    repeated_failure_experiment()

    print("========== CONTEXT SWITCHING ==========")
    context_switch_experiment()

    print("========== STRATEGY WITHOUT MEMORY ==========")
    strategy_experiment(False)

    print("========== STRATEGY WITH MEMORY ==========")
    strategy_experiment(True)

    print("========== PERSISTENT EXPERIENCE ==========")
    persistence_experiment()

    print("========== MEMORY PERFORMANCE ==========")

    for count in (1, 10, 50, 100):
        performance_experiment(
            records=count,
        )

    for blocks in (25, 50):
        performance_experiment(
            records=10,
            blocks=blocks,
        )


if __name__ == "__main__":
    main()
