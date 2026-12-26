from math import ceil, isfinite
from statistics import median

from yeet.control.attempts import (
    AttemptDecision,
    decide_attempt,
)
from yeet.planning.contextual_memory import (
    SceneObjectKind,
    SceneState,
    compare_category,
    decode_state,
    encode_state,
    relative_object,
)

FINISHED_STATUSES = ("mastered", "completed", "won", "skipped")
MINIMUM_PIG_SIMILARITY = 0.65
MINIMUM_BLOCK_SIMILARITY = 0.35


def opening_scene(state):
    anchor = state.slingshot.anchor

    objects = tuple(
        relative_object(
            kind,
            kind.value,
            entity.center,
            entity.bbox.width,
            entity.bbox.height,
            anchor,
        )
        for kind, entities in (
            (SceneObjectKind.PIG, state.pigs),
            (SceneObjectKind.BLOCK, state.blocks),
        )
        for entity in entities
    )

    return encode_state(
        SceneState(
            level_id="opening",
            loaded_bird=state.loaded_bird.species.value,
            available_birds=0,
            objects=objects,
        )
    )


def same_opening(first, second):
    a = decode_state(first)
    b = decode_state(second)

    if a.loaded_bird != b.loaded_bird or not a.pigs or not b.pigs:
        return False

    pigs = compare_category(a.pigs, b.pigs)
    blocks = compare_category(a.blocks, b.blocks)

    return (
        pigs.complete
        and pigs.similarity >= MINIMUM_PIG_SIMILARITY
        and blocks.similarity >= MINIMUM_BLOCK_SIMILARITY
    )


def validate_opening(scene, guard):
    same = guard.get("same")
    different = guard.get("different")

    if same is not None and not same_opening(same, scene):
        raise RuntimeError("Opening scene differs from the expected level")

    if different is not None and same_opening(different, scene):
        raise RuntimeError("Navigation appears to have reopened the previous level")


def reaches_target(result, target_stars=3):
    if not result or result.get("complete") is not True:
        return False

    stars = result.get("stars")

    return (
        result.get("state") == "victory"
        and type(stars) is int
        and stars >= target_stars
    )


def refused_before_launch(report):
    return (
        report.get("worker_error") is True
        and report.get("executed") is False
        and report.get("launch_started") is False
        and "focus" not in (report.get("worker_failure") or "")
    )


def fired_shots(attempt):
    return tuple(
        (float(shot["shot"]["distance"]), float(shot["shot"]["angle"]))
        for shot in attempt["shots"]
        if shot.get("executed") is True and shot.get("shot")
    )


def recoverable_stop(report):
    if report is None:
        return True

    messages = (report.get("worker_failure"), report.get("recovery_error"))

    return not any("focus" in (message or "") for message in messages)


def completed_levels(history):
    return sum(level["status"] in FINISHED_STATUSES for level in history["levels"])


def restore_campaign(history):
    if history.get("schema_version") != 1:
        raise ValueError("Unsupported history version")

    levels = history["levels"]

    finished = [level["status"] in FINISHED_STATUSES for level in levels]

    if False in finished[:-1]:
        raise ValueError("Campaign contains an unfinished earlier level")

    for level in levels:
        for attempt in level["attempts"]:
            if attempt["status"] == "running":
                attempt["status"] = "interrupted"

    history["status"] = "running"
    history.pop("error", None)

    return history


def positive_count(value):
    return type(value) is int and value > 0


def remember_initial_birds(level, report, decision):
    """Only a validated opening shot may set the count later attempts expect."""
    if (
        level.get("initial_birds") is None
        and decision is not AttemptDecision.STOP
        and report.get("executed") is True
        and positive_count(report.get("bird_count"))
    ):
        level["initial_birds"] = report["bird_count"]


def worker_decision(report, expected_birds=None):
    stop = AttemptDecision.STOP, None

    if report.get("worker_error") or report.get("worker_exit_code", 0) != 0:
        return stop

    before = report.get("bird_count")

    if not positive_count(before):
        return stop

    if expected_birds is not None and before != expected_birds:
        return stop

    result = report.get("level_result")

    if result is not None:
        if report.get("outcome_state") != result.get("state"):
            return stop

        return decide_attempt(report), None

    observation = report.get("post_shot") or {}

    if not all(positive_count(observation.get(name)) for name in ("birds", "pigs")):
        return stop

    if decide_attempt(report) is not AttemptDecision.SHOOT:
        return stop

    lifecycle = report.get("shot_lifecycle") or {}
    remaining = lifecycle.get("available_birds")

    if not (
        positive_count(remaining)
        and remaining == before - 1
        and lifecycle.get("launch_confirmed") is True
        and lifecycle.get("inventory_consistent") is True
        and lifecycle.get("ready_for_next_shot") is True
        and lifecycle.get("observed_birds") == remaining
        and observation.get("birds") == remaining
    ):
        return stop

    return AttemptDecision.SHOOT, remaining


def latency_summary(values):
    values = sorted(
        float(value)
        for value in values
        if type(value) in (int, float) and isfinite(value) and value >= 0
    )

    if not values:
        return None

    return {
        "samples": len(values),
        "median": median(values),
        "p95": values[ceil(0.95 * len(values)) - 1],
    }


def summarize_campaign(history):
    levels = history.get("levels", [])

    attempts = [attempt for level in levels for attempt in level["attempts"]]

    shots = [shot for attempt in attempts for shot in attempt["shots"]]

    results = [
        attempt["result"]
        for attempt in attempts
        if attempt.get("result")
        and attempt["result"].get("complete") is True
        and attempt["result"].get("terminal") is True
    ]

    victories = [result for result in results if result.get("state") == "victory"]

    executed = [shot for shot in shots if shot.get("executed") is True]

    elapsed = history.get("elapsed_seconds", 0.0)

    return {
        "levels_started": len(levels),
        "levels_mastered": sum(level["status"] == "mastered" for level in levels),
        "levels_completed": sum(
            level["status"] in ("mastered", "completed") for level in levels
        ),
        "levels_won": sum(level.get("best_stars", 0) > 0 for level in levels),
        "attempts": len(attempts),
        "terminal_attempts": len(results),
        "victories": len(victories),
        "three_star_victories": sum(result.get("stars") == 3 for result in victories),
        "shots_executed": len(executed),
        "elapsed_seconds": elapsed,
        "seconds_per_shot": (elapsed / len(executed) if executed else None),
        "worker_seconds": latency_summary(shot.get("worker_seconds") for shot in shots),
        "planning_ms": latency_summary(shot.get("planning_ms") for shot in executed),
    }
