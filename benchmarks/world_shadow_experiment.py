from statistics import median
from time import perf_counter

from yeet.planning.contextual_memory import (
    ContextualShotMemory,
    SceneObject,
    SceneObjectKind,
    SceneState,
    ShotAction,
    ShotExperience,
    ShotFeedback,
)
from yeet.world.geometry import Point


def timed(function):
    values = []
    result = None
    for _ in range(3):
        start = perf_counter()
        result = function()
        values.append((perf_counter() - start) * 1000)
    return median(values), result


def run(records, candidates, unique_states):
    objects = tuple(
        SceneObject(
            SceneObjectKind.BLOCK,
            "wood",
            Point(100 + 50 * index, 150),
            20,
            40,
        )
        for index in range(12)
    ) + (SceneObject(SceneObjectKind.PIG, "medium", Point(700, 100), 25, 25),)
    scene = SceneState("004", "red", 4, objects)
    memory = ContextualShotMemory()
    for index in range(records):
        offset = index / records if unique_states else 0.0
        first = objects[0]
        moved = SceneObject(
            first.kind,
            first.variant,
            Point(first.position.x + offset, first.position.y),
            first.width,
            first.height,
        )
        before = SceneState("004", "red", 4, (moved, *objects[1:]))
        action = ShotAction(60, 35 + index % 4, "red")
        memory.record(ShotExperience(str(index), before, action, ShotFeedback()))
    actions = tuple(
        ShotAction(60, 35 + index % 4, "red") for index in range(candidates)
    )
    baseline_ms, baseline = timed(
        lambda: tuple(memory.assess(scene, action) for action in actions)
    )
    batch_ms, batch = timed(lambda: memory.assess_many(scene, actions))
    assert baseline == batch
    print(
        f"Records: {records} | Candidates: {candidates} | Unique scenes: {unique_states}"
    )
    print(f"  Independent: {baseline_ms:.3f} ms | Batch: {batch_ms:.3f} ms")
    print(f"  Speedup: {baseline_ms / batch_ms:.2f}x | Equivalent: {baseline == batch}")


if __name__ == "__main__":
    print("========== CONTEXTUAL BATCH ASSESSMENT ==========")
    for count in (10, 100):
        for unique in (False, True):
            run(count, 100, unique)
