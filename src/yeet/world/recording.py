from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Self, TextIO

from yeet.world.serialization import (
    deserialize_state,
    serialize_state,
)
from yeet.world.state import WorldState


@dataclass(frozen=True, slots=True)
class RecordingStats:
    observations: int
    bytes_written: int


def read_states(
    path: str | Path,
) -> Iterator[WorldState]:
    path = Path(path)

    last_frame_id = None
    last_timestamp = None

    with path.open(
        "r",
        encoding="utf-8",
    ) as stream:
        for line_number, line in enumerate(
            stream,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                state = deserialize_state(line)

            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid observation at line {line_number}") from exc

            if last_frame_id is not None and state.frame_id <= last_frame_id:
                raise ValueError(f"Non-increasing frame ID at line {line_number}")

            if last_timestamp is not None and state.timestamp < last_timestamp:
                raise ValueError(f"Decreasing timestamp at line {line_number}")

            last_frame_id = state.frame_id
            last_timestamp = state.timestamp

            yield state


class StateRecorder:
    def __init__(
        self,
        path: str | Path,
        *,
        append: bool = False,
        flush_every: int = 1,
    ) -> None:
        if type(flush_every) is not int or flush_every <= 0:
            raise ValueError("Invalid flush interval")

        self.path = Path(path)
        self.append = append
        self.flush_every = flush_every

        self._stream: TextIO | None = None
        self._observations = 0
        self._bytes_written = 0

        self._last_frame_id: int | None = None
        self._last_timestamp: float | None = None

    @property
    def stats(self) -> RecordingStats:
        return RecordingStats(
            observations=self._observations,
            bytes_written=self._bytes_written,
        )

    @property
    def closed(self) -> bool:
        return self._stream is None

    def open(self) -> None:
        if self._stream is not None:
            raise RuntimeError("Recorder already open")

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._last_frame_id = None
        self._last_timestamp = None

        if self.append and self.path.exists():
            for state in read_states(self.path):
                self._last_frame_id = state.frame_id
                self._last_timestamp = state.timestamp

            if self.path.stat().st_size > 0:
                with self.path.open("rb") as stream:
                    stream.seek(-1, 2)

                    if stream.read(1) != b"\n":
                        raise ValueError("Existing recording lacks final newline")

        mode = "a" if self.append else "x"

        self._stream = self.path.open(
            mode,
            encoding="utf-8",
            newline="\n",
        )

        self._observations = 0
        self._bytes_written = 0

    def write(self, state: WorldState) -> None:
        if self._stream is None:
            raise RuntimeError("Recorder is closed")

        if not isinstance(state, WorldState):
            raise TypeError("Expected WorldState")

        if self._last_frame_id is not None and state.frame_id <= self._last_frame_id:
            raise ValueError("Frame IDs must increase")

        if self._last_timestamp is not None and state.timestamp < self._last_timestamp:
            raise ValueError("Timestamps must not decrease")

        payload = serialize_state(state) + "\n"

        self._stream.write(payload)

        self._observations += 1
        self._bytes_written += len(payload.encode("utf-8"))

        self._last_frame_id = state.frame_id
        self._last_timestamp = state.timestamp

        if self._observations % self.flush_every == 0:
            self._stream.flush()

    def flush(self) -> None:
        if self._stream is None:
            raise RuntimeError("Recorder is closed")

        self._stream.flush()

    def close(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()

            finally:
                self._stream = None

    def __enter__(self) -> Self:
        self.open()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()
