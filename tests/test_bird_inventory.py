from itertools import product
from random import Random

import pytest

from yeet.world.inventory import (
    TRANSITIONS,
    BirdInventory,
    InventoryEvent,
    InventoryState,
    InventoryTransitionError,
    transition,
)


@pytest.mark.parametrize(
    "state,event",
    list(product(InventoryState, InventoryEvent)),
)
def test_transition_table(state, event):
    expected = TRANSITIONS.get((state, event))

    if expected is None:
        with pytest.raises(InventoryTransitionError):
            transition(state, event)
    else:
        assert transition(state, event) == expected


@pytest.mark.parametrize("count", range(21))
def test_initial_inventory(count):
    inventory = BirdInventory(count)
    snapshot = inventory.snapshot()

    assert snapshot.initial_count == count
    assert snapshot.available_count == count
    assert snapshot.consumed_count == 0
    assert snapshot.spent_count == 0
    assert snapshot.revision == 0


def test_initially_loaded():
    snapshot = BirdInventory(4).snapshot()

    assert snapshot.loaded.id == 1
    assert snapshot.waiting_count == 3
    assert snapshot.ready_to_launch


def test_initially_unloaded():
    snapshot = BirdInventory(
        4,
        initially_loaded=False,
    ).snapshot()

    assert snapshot.loaded is None
    assert snapshot.waiting_count == 4
    assert not snapshot.ready_to_launch


def test_empty_inventory():
    snapshot = BirdInventory(0).snapshot()

    assert snapshot.exhausted
    assert snapshot.finished
    assert not snapshot.ready_to_launch


def test_load_next():
    inventory = BirdInventory(
        3,
        initially_loaded=False,
    )

    result = inventory.load_next("load-1")

    assert result.applied
    assert result.snapshot.loaded.id == 1
    assert result.snapshot.available_count == 3


def test_launch_consumes_one_bird():
    inventory = BirdInventory(4)

    result = inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    snapshot = result.snapshot

    assert snapshot.available_count == 3
    assert snapshot.consumed_count == 1
    assert snapshot.loaded is None
    assert snapshot.active.id == 1
    assert snapshot.active.shot_id == "shot-1"

    assert snapshot.active.state == InventoryState.LAUNCHED


def test_flight_does_not_consume_second_bird():
    inventory = BirdInventory(4)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    snapshot = inventory.confirm_flight(
        "shot-1",
        "flight-1",
    ).snapshot

    assert snapshot.available_count == 3

    assert snapshot.active.state == InventoryState.IN_FLIGHT


def test_completion():
    inventory = BirdInventory(4)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.confirm_flight(
        "shot-1",
        "flight-1",
    )

    snapshot = inventory.complete_shot(
        "shot-1",
        "complete-1",
    ).snapshot

    assert snapshot.active is None
    assert snapshot.spent_count == 1
    assert snapshot.available_count == 3


def test_completion_without_flight():
    inventory = BirdInventory(2)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    result = inventory.complete_shot(
        "shot-1",
        "complete-1",
    )

    assert result.snapshot.spent_count == 1
    assert result.snapshot.available_count == 1


def test_duplicate_launch_event():
    inventory = BirdInventory(4)

    first = inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    for _ in range(100):
        duplicate = inventory.confirm_launch(
            "shot-1",
            "launch-1",
        )

        assert not duplicate.applied

        assert duplicate.record == first.record

        assert duplicate.snapshot.available_count == 3

    assert len(inventory.history) == 1
    assert inventory.revision == 1


def test_duplicate_flight_event():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.confirm_flight(
        "shot-1",
        "flight-1",
    )

    result = inventory.confirm_flight(
        "shot-1",
        "flight-1",
    )

    assert not result.applied
    assert inventory.revision == 2


def test_duplicate_completion_event():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.complete_shot(
        "shot-1",
        "complete-1",
    )

    result = inventory.complete_shot(
        "shot-1",
        "complete-1",
    )

    assert not result.applied
    assert result.snapshot.spent_count == 1


def test_duplicate_load_event():
    inventory = BirdInventory(
        3,
        initially_loaded=False,
    )

    inventory.load_next("load-1")

    result = inventory.load_next("load-1")

    assert not result.applied
    assert result.snapshot.loaded.id == 1


def test_replay_after_later_events():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.complete_shot(
        "shot-1",
        "complete-1",
    )

    inventory.load_next("load-2")

    duplicate = inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    assert not duplicate.applied
    assert duplicate.snapshot.loaded.id == 2

    assert duplicate.snapshot.available_count == 2


def test_conflicting_event_identifier():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "event-1",
    )

    before = inventory.snapshot()

    with pytest.raises(InventoryTransitionError):
        inventory.confirm_flight(
            "shot-1",
            "event-1",
        )

    assert inventory.snapshot() == before


def test_conflicting_shot_identifier():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "event-1",
    )

    with pytest.raises(InventoryTransitionError):
        inventory.confirm_launch(
            "shot-2",
            "event-1",
        )


def test_reused_shot_identifier():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.complete_shot(
        "shot-1",
        "complete-1",
    )

    inventory.load_next("load-2")

    with pytest.raises(InventoryTransitionError):
        inventory.confirm_launch(
            "shot-1",
            "launch-2",
        )


def test_cannot_load_twice():
    inventory = BirdInventory(3)

    with pytest.raises(InventoryTransitionError):
        inventory.load_next("load-1")


def test_cannot_launch_without_loaded_bird():
    inventory = BirdInventory(
        3,
        initially_loaded=False,
    )

    with pytest.raises(InventoryTransitionError):
        inventory.confirm_launch(
            "shot-1",
            "launch-1",
        )

    assert inventory.snapshot().available_count == 3


def test_cannot_load_during_flight():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.confirm_flight(
        "shot-1",
        "flight-1",
    )

    with pytest.raises(InventoryTransitionError):
        inventory.load_next("load-2")


def test_cannot_launch_concurrently():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    with pytest.raises(InventoryTransitionError):
        inventory.confirm_launch(
            "shot-2",
            "launch-2",
        )


def test_wrong_flight_shot_id():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    with pytest.raises(InventoryTransitionError):
        inventory.confirm_flight(
            "shot-2",
            "flight-2",
        )


def test_wrong_completion_shot_id():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    with pytest.raises(InventoryTransitionError):
        inventory.complete_shot(
            "shot-2",
            "complete-2",
        )


def test_last_bird_still_in_flight():
    inventory = BirdInventory(1)

    snapshot = inventory.confirm_launch(
        "shot-1",
        "launch-1",
    ).snapshot

    assert snapshot.exhausted
    assert not snapshot.finished

    snapshot = inventory.complete_shot(
        "shot-1",
        "complete-1",
    ).snapshot

    assert snapshot.finished


def test_no_birds_to_load():
    inventory = BirdInventory(0)

    with pytest.raises(InventoryTransitionError):
        inventory.load_next("load-1")


def test_immutable_snapshot():
    inventory = BirdInventory(3)

    before = inventory.snapshot()

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    assert before.available_count == 3
    assert inventory.snapshot().available_count == 2


@pytest.mark.parametrize(
    "observed",
    range(11),
)
def test_reconciliation_does_not_modify_inventory(observed):
    inventory = BirdInventory(5)

    before = inventory.snapshot()

    result = inventory.reconcile(observed)

    assert result.expected_available == 5
    assert result.observed_available == observed
    assert result.difference == observed - 5

    assert result.consistent == (observed == 5)
    assert inventory.snapshot() == before


@pytest.mark.parametrize("count", range(1, 21))
def test_complete_inventory_lifecycle(count):
    inventory = BirdInventory(count)

    for i in range(count):
        shot = f"shot-{i}"

        if i:
            inventory.load_next(f"load-{i}")

        snapshot = inventory.confirm_launch(
            shot,
            f"launch-{i}",
        ).snapshot

        assert snapshot.available_count == (count - i - 1)

        inventory.confirm_flight(
            shot,
            f"flight-{i}",
        )

        snapshot = inventory.complete_shot(
            shot,
            f"complete-{i}",
        ).snapshot

        assert snapshot.spent_count == i + 1

        assert snapshot.available_count + snapshot.consumed_count == count

    assert inventory.snapshot().finished


@pytest.mark.parametrize("seed", range(30))
def test_randomized_event_replays(seed):
    rng = Random(seed)

    count = rng.randint(1, 10)
    inventory = BirdInventory(count)

    events = []

    for i in range(count):
        shot = f"shot-{i}"

        if i:
            event = (
                inventory.load_next,
                (f"load-{i}",),
            )

            event[0](*event[1])
            events.append(event)

        event = (
            inventory.confirm_launch,
            (shot, f"launch-{i}"),
        )

        event[0](*event[1])
        events.append(event)

        if rng.random() < 0.8:
            event = (
                inventory.confirm_flight,
                (shot, f"flight-{i}"),
            )

            event[0](*event[1])
            events.append(event)

        for _ in range(rng.randint(0, 20)):
            callback, arguments = rng.choice(events)

            before = inventory.snapshot()

            result = callback(*arguments)

            assert not result.applied
            assert result.snapshot == before

        event = (
            inventory.complete_shot,
            (shot, f"complete-{i}"),
        )

        event[0](*event[1])
        events.append(event)

        snapshot = inventory.snapshot()

        assert snapshot.available_count + snapshot.consumed_count == count

        assert snapshot.available_count == (count - i - 1)

    assert inventory.snapshot().finished


def test_history_revision_order():
    inventory = BirdInventory(2)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.confirm_flight(
        "shot-1",
        "flight-1",
    )

    inventory.complete_shot(
        "shot-1",
        "complete-1",
    )

    assert [record.revision for record in inventory.history] == [1, 2, 3]


def test_reset():
    inventory = BirdInventory(3)

    inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    inventory.reset(5)

    assert inventory.revision == 0
    assert not inventory.history
    assert inventory.snapshot().available_count == 5

    result = inventory.confirm_launch(
        "shot-1",
        "launch-1",
    )

    assert result.applied
    assert result.snapshot.available_count == 4


@pytest.mark.parametrize(
    "count",
    [-1, -10, -100],
)
def test_negative_initial_count(count):
    with pytest.raises(ValueError):
        BirdInventory(count)


@pytest.mark.parametrize(
    "count",
    [1.5, "3", True, None],
)
def test_invalid_initial_count_type(count):
    with pytest.raises(TypeError):
        BirdInventory(count)


@pytest.mark.parametrize(
    "event_id",
    ["", " ", "   "],
)
def test_empty_event_identifier(event_id):
    inventory = BirdInventory(3)

    with pytest.raises(ValueError):
        inventory.confirm_launch(
            "shot-1",
            event_id,
        )

    assert inventory.revision == 0


def test_invalid_observed_count():
    inventory = BirdInventory(3)

    with pytest.raises(ValueError):
        inventory.reconcile(-1)


def test_unknown_bird():
    snapshot = BirdInventory(3).snapshot()

    with pytest.raises(KeyError):
        snapshot.get(4)
