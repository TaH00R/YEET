import subprocess
from dataclasses import dataclass
from time import perf_counter_ns

from yeet.capture.screen import validate_flight_window
from yeet.control.mouse import MouseController


@dataclass(frozen=True, slots=True)
class ReleaseEvent:
    started_ns: int
    completed_ns: int

    def __post_init__(self) -> None:
        if self.started_ns < 0:
            raise ValueError("Invalid release timestamp")

        if self.completed_ns < self.started_ns:
            raise ValueError("Invalid release interval")

    @property
    def timestamp_ns(self) -> int:
        return (self.started_ns + self.completed_ns) // 2

    @property
    def duration_ms(self) -> float:
        return (self.completed_ns - self.started_ns) / 1e6

    @property
    def uncertainty_ms(self) -> float:
        return self.duration_ms / 2


class TimedMouseController(MouseController):
    def __init__(self, mapper) -> None:
        super().__init__(mapper)
        self.last_release: ReleaseEvent | None = None

    def press_before(
        self,
        deadline_ns: int,
    ) -> tuple[int, int] | None:
        if perf_counter_ns() > deadline_ns:
            return None

        validate_flight_window(self.mapper.window)

        started = perf_counter_ns()

        if started > deadline_ns:
            return None

        try:
            self._run("click", "0x40")
        except subprocess.SubprocessError:
            self.release()
            raise

        completed = perf_counter_ns()

        return started, completed

    def release(self) -> None:
        self.last_release = None

        started = perf_counter_ns()

        super().release()

        completed = perf_counter_ns()

        self.last_release = ReleaseEvent(
            started_ns=started,
            completed_ns=completed,
        )
