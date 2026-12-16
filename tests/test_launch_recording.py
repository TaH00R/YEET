import json
from types import SimpleNamespace

import numpy as np
import pytest

from yeet.capture.flight import FlightFrame, FlightRecording
from yeet.control.coordinates import Point
from yeet.control.launch_recording import (
    launch_metadata,
    record_controlled_launch,
    save_recording,
)


@pytest.fixture
def recording():
    image = np.zeros(
        (100, 160, 3),
        dtype=np.uint8,
    )

    return FlightRecording(
        tuple(
            FlightFrame(
                index=index,
                timestamp_ns=1_000_000_000 + index * 100_000_000,
                capture_duration_ns=10_000_000,
                image=image.copy(),
            )
            for index in range(10)
        )
    )


@pytest.fixture
def event():
    return SimpleNamespace(
        timestamp_ns=1_300_000_000,
        started_ns=1_290_000_000,
        completed_ns=1_310_000_000,
        duration_ms=20.0,
        uncertainty_ms=10.0,
    )


@pytest.fixture
def anchor():
    return Point(80, 50)


@pytest.fixture
def release():
    return Point(50, 90)


def test_launch_metadata(
    recording,
    anchor,
    release,
    event,
):
    metadata = launch_metadata(
        recording,
        anchor,
        release,
        event,
    )

    assert metadata["schema_version"] == 1
    assert metadata["width"] == 160
    assert metadata["height"] == 100
    assert metadata["fps"] == pytest.approx(10)
    assert metadata["duration"] == pytest.approx(0.9)

    launch = metadata["launch"]

    assert launch["distance"] == pytest.approx(50)
    assert launch["angle"] == pytest.approx(53.130102)
    assert launch["release_time"] == pytest.approx(0.3)
    assert launch["pullback"] == {"x": 30, "y": 40}


def test_release_timing(
    recording,
    anchor,
    release,
    event,
):
    metadata = launch_metadata(
        recording,
        anchor,
        release,
        event,
    )

    launch = metadata["launch"]

    assert launch["release_timestamp_ns"] == event.timestamp_ns
    assert launch["release_duration_ms"] == 20
    assert launch["release_uncertainty_ms"] == 10


@pytest.mark.parametrize(
    "timestamp",
    [
        900_000_000,
        2_000_000_000,
    ],
)
def test_release_outside_recording(
    recording,
    anchor,
    release,
    event,
    timestamp,
):
    event.timestamp_ns = timestamp

    with pytest.raises(ValueError):
        launch_metadata(
            recording,
            anchor,
            release,
            event,
        )


def test_empty_recording(anchor, release, event):
    with pytest.raises(ValueError):
        launch_metadata(
            FlightRecording(()),
            anchor,
            release,
            event,
        )


def test_save_recording(
    recording,
    anchor,
    release,
    event,
    tmp_path,
):
    metadata = launch_metadata(
        recording,
        anchor,
        release,
        event,
    )

    output = tmp_path / "flight"

    save_recording(
        recording,
        metadata,
        output,
    )

    files = sorted(output.glob("*.png"))

    assert len(files) == 10
    assert files[0].name == "000000.png"
    assert files[-1].name == "000009.png"

    saved = json.loads((output / "metadata.json").read_text())

    assert len(saved["frames"]) == 10
    assert saved["frames"][0]["time"] == 0
    assert saved["frames"][-1]["time"] == pytest.approx(0.9)


def test_save_does_not_mutate_metadata(
    recording,
    anchor,
    release,
    event,
    tmp_path,
):
    metadata = launch_metadata(
        recording,
        anchor,
        release,
        event,
    )

    save_recording(
        recording,
        metadata,
        tmp_path / "flight",
    )

    assert metadata["frames"] == []


def test_existing_output_rejected(
    recording,
    anchor,
    release,
    event,
    tmp_path,
):
    metadata = launch_metadata(
        recording,
        anchor,
        release,
        event,
    )

    with pytest.raises(FileExistsError):
        save_recording(
            recording,
            metadata,
            tmp_path,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"duration": 1},
        {"duration": float("nan")},
        {"fps": 0},
        {"fps": float("inf")},
        {"delay": -1},
        {"delay": float("nan")},
    ],
)
def test_invalid_recording_configuration(
    anchor,
    release,
    tmp_path,
    kwargs,
):
    with pytest.raises(ValueError):
        record_controlled_launch(
            None,
            None,
            anchor,
            release,
            tmp_path / "flight",
            **kwargs,
        )
