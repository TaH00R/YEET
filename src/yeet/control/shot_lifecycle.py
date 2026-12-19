from dataclasses import dataclass
from enum import StrEnum
from math import isfinite

from yeet.world.inventory import BirdInventory


class ShotPhase(StrEnum):
    READY = "ready"
    RELEASED = "released"
    LAUNCHED = "launched"
    IN_FLIGHT = "in_flight"
    SETTLING = "settling"
    COMPLETE = "complete"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class ShotObservation:
    timestamp: float
    settled: bool = False
    launch_detected: bool = False
    flight_detected: bool = False
    next_bird_loaded: bool = False
    terminal: bool = False
    observed_birds: int | None = None
    observed_pigs: int | None = None
    observed_blocks: int | None = None

    def __post_init__(self):
        if not isfinite(self.timestamp):
            raise ValueError("Invalid observation timestamp")

        for count in (
            self.observed_birds,
            self.observed_pigs,
            self.observed_blocks,
        ):
            if count is not None and count < 0:
                raise ValueError("Invalid observation count")


@dataclass(frozen=True, slots=True)
class ShotLifecycleSnapshot:
    shot_id: str | None
    phase: ShotPhase
    initial_birds: int
    available_birds: int
    consumed_birds: int
    observed_birds: int | None
    inventory_consistent: bool | None
    launch_confirmed: bool
    flight_confirmed: bool
    settled: bool
    terminal: bool
    ready_for_next_shot: bool


class ShotLifecycle:
    def __init__(
        self,
        initial_birds: int,
        *,
        initially_loaded: bool = True,
    ):
        self.inventory = BirdInventory(
            initial_birds,
            initially_loaded=initially_loaded,
        )

        self.phase = ShotPhase.READY

        self.shot_id = None
        self.release_timestamp = None
        self.last_timestamp = None

        self.launch_confirmed = False
        self.flight_confirmed = False
        self.settled = False
        self.terminal = False

        self.observed_birds = None
        self.observed_pigs = None
        self.observed_blocks = None

        self._shot_number = 0

    def begin_release(
        self,
        timestamp: float,
    ) -> str:
        if not isfinite(timestamp):
            raise ValueError("Invalid release timestamp")

        if self.phase not in (
            ShotPhase.READY,
            ShotPhase.COMPLETE,
        ):
            raise RuntimeError("Previous shot unresolved")

        if self.terminal:
            raise RuntimeError("Level already completed")

        if not self.inventory.snapshot().ready_to_launch:
            raise RuntimeError("Inventory not ready")

        self._shot_number += 1
        self.shot_id = f"shot-{self._shot_number:04d}"

        self.release_timestamp = timestamp
        self.last_timestamp = timestamp

        self.launch_confirmed = False
        self.flight_confirmed = False
        self.settled = False

        self.observed_birds = None
        self.observed_pigs = None
        self.observed_blocks = None

        self.phase = ShotPhase.RELEASED

        return self.shot_id

    def confirm_launch(self):
        if self.shot_id is None:
            raise RuntimeError("No active shot")

        if self.launch_confirmed:
            return

        self.inventory.confirm_launch(
            self.shot_id,
            f"{self.shot_id}:launch",
        )

        self.launch_confirmed = True
        self.phase = ShotPhase.LAUNCHED

    def confirm_flight(self):
        if self.shot_id is None:
            raise RuntimeError("No active shot")

        if self.flight_confirmed:
            return

        self.confirm_launch()

        self.inventory.confirm_flight(
            self.shot_id,
            f"{self.shot_id}:flight",
        )

        self.flight_confirmed = True
        self.phase = ShotPhase.IN_FLIGHT

    def observe(
        self,
        observation: ShotObservation,
    ) -> ShotLifecycleSnapshot:
        if self.shot_id is None:
            raise RuntimeError("No active shot")

        if self.phase == ShotPhase.COMPLETE:
            return self.snapshot()

        if (
            self.last_timestamp is not None
            and observation.timestamp < self.last_timestamp
        ):
            raise ValueError("Observation timestamp regressed")

        self.last_timestamp = observation.timestamp

        if observation.observed_birds is not None:
            self.observed_birds = observation.observed_birds

        if observation.observed_pigs is not None:
            self.observed_pigs = observation.observed_pigs

        if observation.observed_blocks is not None:
            self.observed_blocks = observation.observed_blocks

        self.terminal |= observation.terminal
        self.settled = observation.settled

        if observation.launch_detected:
            self.confirm_launch()

        if observation.flight_detected:
            self.confirm_flight()

        if not self.launch_confirmed:
            if self.settled or self.terminal:
                self.phase = ShotPhase.UNCERTAIN

            return self.snapshot()

        if not self.settled and not self.terminal:
            self.phase = ShotPhase.SETTLING
            return self.snapshot()

        if not self.terminal and not observation.next_bird_loaded:
            self.phase = ShotPhase.SETTLING
            return self.snapshot()

        self.inventory.complete_shot(
            self.shot_id,
            f"{self.shot_id}:complete",
        )

        inventory = self.inventory.snapshot()

        if (
            observation.next_bird_loaded
            and not self.terminal
            and inventory.waiting_count > 0
        ):
            self.inventory.load_next(
                f"{self.shot_id}:next",
            )

        self.phase = ShotPhase.COMPLETE

        return self.snapshot()

    def snapshot(self) -> ShotLifecycleSnapshot:
        inventory = self.inventory.snapshot()

        consistent = None

        if self.observed_birds is not None:
            consistent = self.inventory.reconcile(self.observed_birds).consistent

        ready = (
            self.phase == ShotPhase.COMPLETE
            and inventory.ready_to_launch
            and not self.terminal
            and consistent is True
        )

        return ShotLifecycleSnapshot(
            shot_id=self.shot_id,
            phase=self.phase,
            initial_birds=inventory.initial_count,
            available_birds=inventory.available_count,
            consumed_birds=inventory.consumed_count,
            observed_birds=self.observed_birds,
            inventory_consistent=consistent,
            launch_confirmed=self.launch_confirmed,
            flight_confirmed=self.flight_confirmed,
            settled=self.settled,
            terminal=self.terminal,
            ready_for_next_shot=ready,
        )
