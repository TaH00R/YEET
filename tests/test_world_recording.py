from dataclasses import replace

import pytest

from yeet.world.geometry import FrameSize
from yeet.world.recording import (
    StateRecorder,
    read_states,
)
from yeet.world.serialization import serialize_state
from yeet.world.state import WorldPhase, WorldState


@pytest.fixture
def state():
    return WorldState(
        frame_id=1,
        timestamp=0.1,
        frame_size=FrameSize(1840, 1053),
        phase=WorldPhase.PLAYING,
    )


def test_single_observation(tmp_path, state):
    path = tmp_path / "states.jsonl"

    with StateRecorder(path) as recorder:
        recorder.write(state)

    assert list(read_states(path)) == [state]


def test_multiple_observations(tmp_path, state):
    path = tmp_path / "states.jsonl"

    states = [
        replace(
            state,
            frame_id=index,
            timestamp=index * 0.1,
        )
        for index in range(1, 11)
    ]

    with StateRecorder(path) as recorder:
        for item in states:
            recorder.write(item)

    assert list(read_states(path)) == states


def test_recording_statistics(tmp_path, state):
    path = tmp_path / "states.jsonl"

    with StateRecorder(path) as recorder:
        recorder.write(state)

        assert recorder.stats.observations == 1

    assert recorder.stats.bytes_written == path.stat().st_size


def test_context_manager_closes(tmp_path, state):
    path = tmp_path / "states.jsonl"

    recorder = StateRecorder(path)

    assert recorder.closed

    with recorder:
        assert not recorder.closed
        recorder.write(state)

    assert recorder.closed


def test_close_idempotent(tmp_path):
    recorder = StateRecorder(tmp_path / "states.jsonl")

    recorder.close()
    recorder.close()

    assert recorder.closed


def test_write_closed_recorder(tmp_path, state):
    recorder = StateRecorder(tmp_path / "states.jsonl")

    with pytest.raises(RuntimeError):
        recorder.write(state)


def test_double_open(tmp_path):
    recorder = StateRecorder(tmp_path / "states.jsonl")

    with recorder, pytest.raises(RuntimeError):
        recorder.open()


def test_append_mode(tmp_path, state):
    path = tmp_path / "states.jsonl"

    second = replace(
        state,
        frame_id=2,
        timestamp=0.2,
    )

    with StateRecorder(path) as recorder:
        recorder.write(state)

    with StateRecorder(
        path,
        append=True,
    ) as recorder:
        recorder.write(second)

    assert list(read_states(path)) == [
        state,
        second,
    ]


def test_existing_recording_protected(
    tmp_path,
    state,
):
    path = tmp_path / "states.jsonl"

    with StateRecorder(path) as recorder:
        recorder.write(state)

    with pytest.raises(FileExistsError), StateRecorder(path):
        pass

    assert list(read_states(path)) == [state]


def test_append_duplicate_frame(tmp_path, state):
    path = tmp_path / "states.jsonl"

    with StateRecorder(path) as recorder:
        recorder.write(state)

    with (
        StateRecorder(
            path,
            append=True,
        ) as recorder,
        pytest.raises(ValueError),
    ):
        recorder.write(state)


def test_duplicate_frame_id(tmp_path, state):
    path = tmp_path / "states.jsonl"

    with StateRecorder(path) as recorder:
        recorder.write(state)

        with pytest.raises(ValueError):
            recorder.write(state)


def test_decreasing_timestamp(tmp_path, state):
    path = tmp_path / "states.jsonl"

    with StateRecorder(path) as recorder:
        recorder.write(state)

        with pytest.raises(ValueError):
            recorder.write(
                replace(
                    state,
                    frame_id=2,
                    timestamp=0.0,
                )
            )


def test_equal_timestamp_allowed(tmp_path, state):
    path = tmp_path / "states.jsonl"

    second = replace(
        state,
        frame_id=2,
    )

    with StateRecorder(path) as recorder:
        recorder.write(state)
        recorder.write(second)

    assert len(list(read_states(path))) == 2


def test_empty_recording(tmp_path):
    path = tmp_path / "states.jsonl"

    with StateRecorder(path):
        pass

    assert list(read_states(path)) == []


def test_invalid_recording_line(tmp_path, state):
    path = tmp_path / "states.jsonl"

    path.write_text(serialize_state(state) + "\ninvalid\n")

    with pytest.raises(
        ValueError,
        match="line 2",
    ):
        list(read_states(path))


def test_reader_rejects_duplicate_frames(
    tmp_path,
    state,
):
    path = tmp_path / "states.jsonl"

    payload = serialize_state(state)

    path.write_text(payload + "\n" + payload + "\n")

    with pytest.raises(
        ValueError,
        match="Non-increasing",
    ):
        list(read_states(path))


def test_reader_rejects_decreasing_time(
    tmp_path,
    state,
):
    path = tmp_path / "states.jsonl"

    second = replace(
        state,
        frame_id=2,
        timestamp=0.0,
    )

    path.write_text(serialize_state(state) + "\n" + serialize_state(second) + "\n")

    with pytest.raises(
        ValueError,
        match="Decreasing timestamp",
    ):
        list(read_states(path))


def test_blank_lines_ignored(tmp_path, state):
    path = tmp_path / "states.jsonl"

    path.write_text("\n" + serialize_state(state) + "\n\n")

    assert list(read_states(path)) == [state]


def test_append_requires_final_newline(
    tmp_path,
    state,
):
    path = tmp_path / "states.jsonl"

    path.write_text(serialize_state(state))

    with (
        pytest.raises(ValueError),
        StateRecorder(
            path,
            append=True,
        ),
    ):
        pass


def test_buffered_recording(tmp_path, state):
    path = tmp_path / "states.jsonl"

    with StateRecorder(
        path,
        flush_every=100,
    ) as recorder:
        recorder.write(state)

    assert list(read_states(path)) == [state]


def test_manual_flush(tmp_path, state):
    path = tmp_path / "states.jsonl"

    with StateRecorder(
        path,
        flush_every=100,
    ) as recorder:
        recorder.write(state)
        recorder.flush()

        assert path.stat().st_size > 0


def test_flush_closed_recorder(tmp_path):
    recorder = StateRecorder(tmp_path / "states.jsonl")

    with pytest.raises(RuntimeError):
        recorder.flush()


def test_parent_directories_created(
    tmp_path,
    state,
):
    path = tmp_path / "nested" / "recordings" / "states.jsonl"

    with StateRecorder(path) as recorder:
        recorder.write(state)

    assert path.exists()


@pytest.mark.parametrize(
    "flush_every",
    [0, -1, True, 1.5],
)
def test_invalid_flush_interval(
    tmp_path,
    flush_every,
):
    with pytest.raises(ValueError):
        StateRecorder(
            tmp_path / "states.jsonl",
            flush_every=flush_every,
        )
