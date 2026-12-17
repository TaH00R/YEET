from dataclasses import dataclass, replace
from enum import StrEnum


class InventoryState(StrEnum):
    WAITING = "waiting"
    LOADED = "loaded"
    LAUNCHED = "launched"
    IN_FLIGHT = "in_flight"
    SPENT = "spent"


class InventoryEvent(StrEnum):
    LOAD = "load"
    LAUNCH = "launch"
    FLIGHT_DETECTED = "flight_detected"
    SHOT_COMPLETED = "shot_completed"


class InventoryTransitionError(RuntimeError):
    pass


AVAILABLE_STATES = frozenset(
    {
        InventoryState.WAITING,
        InventoryState.LOADED,
    }
)

ACTIVE_STATES = frozenset(
    {
        InventoryState.LAUNCHED,
        InventoryState.IN_FLIGHT,
    }
)


TRANSITIONS = {
    (
        InventoryState.WAITING,
        InventoryEvent.LOAD,
    ): InventoryState.LOADED,
    (
        InventoryState.LOADED,
        InventoryEvent.LAUNCH,
    ): InventoryState.LAUNCHED,
    (
        InventoryState.LAUNCHED,
        InventoryEvent.FLIGHT_DETECTED,
    ): InventoryState.IN_FLIGHT,
    (
        InventoryState.LAUNCHED,
        InventoryEvent.SHOT_COMPLETED,
    ): InventoryState.SPENT,
    (
        InventoryState.IN_FLIGHT,
        InventoryEvent.SHOT_COMPLETED,
    ): InventoryState.SPENT,
}


def transition(
    state: InventoryState,
    event: InventoryEvent,
) -> InventoryState:
    if not isinstance(state, InventoryState):
        raise TypeError("Invalid inventory state")

    if not isinstance(event, InventoryEvent):
        raise TypeError("Invalid inventory event")

    result = TRANSITIONS.get((state, event))

    if result is None:
        raise InventoryTransitionError(f"Cannot apply {event.value} to {state.value}")

    return result


@dataclass(frozen=True, slots=True)
class InventoryBird:
    id: int
    state: InventoryState
    shot_id: str | None = None

    @property
    def available(self) -> bool:
        return self.state in AVAILABLE_STATES

    @property
    def active(self) -> bool:
        return self.state in ACTIVE_STATES

    @property
    def consumed(self) -> bool:
        return not self.available


@dataclass(frozen=True, slots=True)
class InventorySnapshot:
    birds: tuple[InventoryBird, ...]
    revision: int

    @property
    def initial_count(self) -> int:
        return len(self.birds)

    @property
    def available_count(self) -> int:
        return sum(bird.available for bird in self.birds)

    @property
    def consumed_count(self) -> int:
        return sum(bird.consumed for bird in self.birds)

    @property
    def waiting_count(self) -> int:
        return sum(bird.state == InventoryState.WAITING for bird in self.birds)

    @property
    def spent_count(self) -> int:
        return sum(bird.state == InventoryState.SPENT for bird in self.birds)

    @property
    def loaded(self) -> InventoryBird | None:
        return next(
            (bird for bird in self.birds if bird.state == InventoryState.LOADED),
            None,
        )

    @property
    def active(self) -> InventoryBird | None:
        return next(
            (bird for bird in self.birds if bird.active),
            None,
        )

    @property
    def exhausted(self) -> bool:
        return self.available_count == 0

    @property
    def finished(self) -> bool:
        return self.exhausted and self.active is None

    @property
    def ready_to_launch(self) -> bool:
        return self.loaded is not None and self.active is None

    def get(self, bird_id: int) -> InventoryBird:
        if type(bird_id) is not int:
            raise TypeError("Invalid bird ID type")

        if not 1 <= bird_id <= len(self.birds):
            raise KeyError(bird_id)

        return self.birds[bird_id - 1]


@dataclass(frozen=True, slots=True)
class InventoryRecord:
    event_id: str
    event: InventoryEvent
    bird_id: int
    previous_state: InventoryState
    current_state: InventoryState
    shot_id: str | None
    revision: int


@dataclass(frozen=True, slots=True)
class InventoryUpdate:
    snapshot: InventorySnapshot
    record: InventoryRecord
    applied: bool


@dataclass(frozen=True, slots=True)
class InventoryReconciliation:
    expected_available: int
    observed_available: int
    difference: int

    @property
    def consistent(self) -> bool:
        return self.difference == 0


def validate_identifier(value: str) -> None:
    if not isinstance(value, str):
        raise TypeError("Invalid identifier type")

    if not value.strip():
        raise ValueError("Empty identifier")


class BirdInventory:
    def __init__(
        self,
        initial_count: int,
        *,
        initially_loaded: bool = True,
    ) -> None:
        self.reset(
            initial_count,
            initially_loaded=initially_loaded,
        )

    def reset(
        self,
        initial_count: int,
        *,
        initially_loaded: bool = True,
    ) -> None:
        if type(initial_count) is not int:
            raise TypeError("Invalid bird count type")

        if initial_count < 0:
            raise ValueError("Invalid bird count")

        if type(initially_loaded) is not bool:
            raise TypeError("Invalid loaded flag")

        self._birds = [
            InventoryBird(
                id=i + 1,
                state=(
                    InventoryState.LOADED
                    if i == 0 and initially_loaded
                    else InventoryState.WAITING
                ),
            )
            for i in range(initial_count)
        ]

        self._revision = 0

        self._history: list[InventoryRecord] = []
        self._events: dict[str, InventoryRecord] = {}
        self._shots: dict[str, int] = {}

    @property
    def history(self) -> tuple[InventoryRecord, ...]:
        return tuple(self._history)

    @property
    def revision(self) -> int:
        return self._revision

    def snapshot(self) -> InventorySnapshot:
        return InventorySnapshot(
            birds=tuple(self._birds),
            revision=self._revision,
        )

    def _find_state(
        self,
        state: InventoryState,
    ) -> InventoryBird | None:
        return next(
            (bird for bird in self._birds if bird.state == state),
            None,
        )

    def _active(self) -> InventoryBird | None:
        return next(
            (bird for bird in self._birds if bird.active),
            None,
        )

    def _replay(
        self,
        event_id: str,
        event: InventoryEvent,
        shot_id: str | None = None,
    ) -> InventoryUpdate | None:
        validate_identifier(event_id)

        if shot_id is not None:
            validate_identifier(shot_id)

        previous = self._events.get(event_id)

        if previous is None:
            return None

        if previous.event != event or previous.shot_id != shot_id:
            raise InventoryTransitionError("Conflicting event identifier")

        return InventoryUpdate(
            snapshot=self.snapshot(),
            record=previous,
            applied=False,
        )

    def _apply(
        self,
        bird: InventoryBird,
        event: InventoryEvent,
        event_id: str,
        shot_id: str | None = None,
    ) -> InventoryUpdate:
        state = transition(
            bird.state,
            event,
        )

        updated = replace(
            bird,
            state=state,
            shot_id=shot_id,
        )

        self._revision += 1
        self._birds[bird.id - 1] = updated

        record = InventoryRecord(
            event_id=event_id,
            event=event,
            bird_id=bird.id,
            previous_state=bird.state,
            current_state=state,
            shot_id=shot_id,
            revision=self._revision,
        )

        self._history.append(record)
        self._events[event_id] = record

        return InventoryUpdate(
            snapshot=self.snapshot(),
            record=record,
            applied=True,
        )

    def load_next(
        self,
        event_id: str,
    ) -> InventoryUpdate:
        replay = self._replay(
            event_id,
            InventoryEvent.LOAD,
        )

        if replay is not None:
            return replay

        if self._active() is not None:
            raise InventoryTransitionError("Previous shot is still active")

        if self._find_state(InventoryState.LOADED) is not None:
            raise InventoryTransitionError("Slingshot is already loaded")

        bird = self._find_state(InventoryState.WAITING)

        if bird is None:
            raise InventoryTransitionError("No waiting birds")

        return self._apply(
            bird,
            InventoryEvent.LOAD,
            event_id,
        )

    def confirm_launch(
        self,
        shot_id: str,
        event_id: str,
    ) -> InventoryUpdate:
        validate_identifier(shot_id)

        replay = self._replay(
            event_id,
            InventoryEvent.LAUNCH,
            shot_id,
        )

        if replay is not None:
            return replay

        if shot_id in self._shots:
            raise InventoryTransitionError("Shot identifier already used")

        if self._active() is not None:
            raise InventoryTransitionError("Another shot is still active")

        bird = self._find_state(InventoryState.LOADED)

        if bird is None:
            raise InventoryTransitionError("No loaded bird")

        result = self._apply(
            bird,
            InventoryEvent.LAUNCH,
            event_id,
            shot_id,
        )

        self._shots[shot_id] = bird.id

        return result

    def confirm_flight(
        self,
        shot_id: str,
        event_id: str,
    ) -> InventoryUpdate:
        validate_identifier(shot_id)

        replay = self._replay(
            event_id,
            InventoryEvent.FLIGHT_DETECTED,
            shot_id,
        )

        if replay is not None:
            return replay

        bird = self._active()

        if bird is None or bird.shot_id != shot_id:
            raise InventoryTransitionError("Shot is not active")

        return self._apply(
            bird,
            InventoryEvent.FLIGHT_DETECTED,
            event_id,
            shot_id,
        )

    def complete_shot(
        self,
        shot_id: str,
        event_id: str,
    ) -> InventoryUpdate:
        validate_identifier(shot_id)

        replay = self._replay(
            event_id,
            InventoryEvent.SHOT_COMPLETED,
            shot_id,
        )

        if replay is not None:
            return replay

        bird = self._active()

        if bird is None or bird.shot_id != shot_id:
            raise InventoryTransitionError("Shot is not active")

        return self._apply(
            bird,
            InventoryEvent.SHOT_COMPLETED,
            event_id,
            shot_id,
        )

    def reconcile(
        self,
        observed_available: int,
    ) -> InventoryReconciliation:
        if type(observed_available) is not int:
            raise TypeError("Invalid observed count type")

        if observed_available < 0:
            raise ValueError("Invalid observed count")

        expected = self.snapshot().available_count

        return InventoryReconciliation(
            expected_available=expected,
            observed_available=observed_available,
            difference=observed_available - expected,
        )
