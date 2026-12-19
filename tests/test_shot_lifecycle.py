import pytest

from yeet.control.shot_lifecycle import (
    ShotLifecycle,
    ShotObservation,
    ShotPhase,
)


def test_initial_inventory():
    lifecycle = ShotLifecycle(3)

    state = lifecycle.snapshot()

    assert state.phase == ShotPhase.READY
    assert state.available_birds == 3
    assert state.consumed_birds == 0


def test_release_does_not_consume_bird():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    state = lifecycle.snapshot()

    assert state.phase == ShotPhase.RELEASED
    assert state.available_birds == 3


def test_confirmed_launch_consumes_one():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)
    lifecycle.confirm_launch()

    state = lifecycle.snapshot()

    assert state.available_birds == 2
    assert state.consumed_birds == 1
    assert state.launch_confirmed


def test_duplicate_launch_is_idempotent():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)
    lifecycle.confirm_launch()
    lifecycle.confirm_launch()

    assert lifecycle.snapshot().consumed_birds == 1


def test_flight_confirmation():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)
    lifecycle.confirm_flight()

    state = lifecycle.snapshot()

    assert state.phase == ShotPhase.IN_FLIGHT
    assert state.launch_confirmed
    assert state.flight_confirmed


def test_unverified_release():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    state = lifecycle.observe(
        ShotObservation(
            timestamp=2.0,
            settled=True,
            observed_birds=3,
        )
    )

    assert state.phase == ShotPhase.UNCERTAIN
    assert state.available_birds == 3
    assert not state.ready_for_next_shot


def test_successful_shot():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    state = lifecycle.observe(
        ShotObservation(
            timestamp=5.0,
            settled=True,
            launch_detected=True,
            next_bird_loaded=True,
            observed_birds=2,
        )
    )

    assert state.phase == ShotPhase.COMPLETE
    assert state.available_birds == 2
    assert state.inventory_consistent
    assert state.ready_for_next_shot


def test_inventory_mismatch_blocks_next_shot():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    state = lifecycle.observe(
        ShotObservation(
            timestamp=5.0,
            settled=True,
            launch_detected=True,
            next_bird_loaded=True,
            observed_birds=3,
        )
    )

    assert state.phase == ShotPhase.COMPLETE
    assert state.available_birds == 2
    assert not state.inventory_consistent
    assert not state.ready_for_next_shot


def test_unsettled_shot_blocks_progress():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    state = lifecycle.observe(
        ShotObservation(
            timestamp=2.0,
            launch_detected=True,
            next_bird_loaded=True,
            observed_birds=2,
        )
    )

    assert state.phase == ShotPhase.SETTLING
    assert not state.ready_for_next_shot


def test_terminal_outcome():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    state = lifecycle.observe(
        ShotObservation(
            timestamp=5.0,
            launch_detected=True,
            terminal=True,
        )
    )

    assert state.phase == ShotPhase.COMPLETE
    assert state.terminal
    assert not state.ready_for_next_shot


def test_second_shot():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    lifecycle.observe(
        ShotObservation(
            timestamp=5.0,
            settled=True,
            launch_detected=True,
            next_bird_loaded=True,
            observed_birds=2,
        )
    )

    lifecycle.begin_release(6.0)

    state = lifecycle.observe(
        ShotObservation(
            timestamp=10.0,
            settled=True,
            launch_detected=True,
            next_bird_loaded=True,
            observed_birds=1,
        )
    )

    assert state.available_birds == 1
    assert state.consumed_birds == 2


def test_overlapping_shots_rejected():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    with pytest.raises(RuntimeError):
        lifecycle.begin_release(2.0)


def test_timestamp_regression():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(5.0)

    with pytest.raises(ValueError):
        lifecycle.observe(
            ShotObservation(
                timestamp=4.0,
            )
        )


def test_duplicate_completion():
    lifecycle = ShotLifecycle(3)

    lifecycle.begin_release(1.0)

    observation = ShotObservation(
        timestamp=5.0,
        settled=True,
        launch_detected=True,
        next_bird_loaded=True,
        observed_birds=2,
    )

    first = lifecycle.observe(observation)
    second = lifecycle.observe(observation)

    assert first == second
