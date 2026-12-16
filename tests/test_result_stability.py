import numpy as np
import pytest

from yeet.vision.result_stability import (
    ResultStabilityConfig,
    ResultStabilizer,
    changed_ratio,
    extract_score_region,
    extract_star_region,
    result_changed_ratio,
    star_coverages,
)


class FakeClock:
    def __init__(self):
        self.time = 0.0

    def __call__(self):
        return self.time

    def sleep(self, duration):
        self.time += duration


def make_frame(stars=0, score=0):
    frame = np.zeros(
        (600, 1000, 3),
        dtype=np.uint8,
    )

    region = extract_star_region(frame)

    sections = np.array_split(
        region,
        3,
        axis=1,
    )

    for section in sections[:stars]:
        section[30:120, 20:100] = (
            0,
            200,
            255,
        )

    if score:
        extract_score_region(frame)[:] = score

    return frame


@pytest.mark.parametrize("stars", range(4))
def test_star_coverage(stars):
    coverage = star_coverages(make_frame(stars))

    assert len(coverage) == 3

    assert sum(value >= 0.10 for value in coverage) == stars


def test_identical_frames():
    frame = make_frame(2)

    assert (
        changed_ratio(
            frame,
            frame,
            12,
        )
        == 0
    )


def test_different_frames():
    first = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )

    second = np.full_like(
        first,
        255,
    )

    assert (
        changed_ratio(
            first,
            second,
            12,
        )
        == 1
    )


def test_small_pixel_noise():
    first = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )

    second = np.full_like(
        first,
        5,
    )

    assert (
        changed_ratio(
            first,
            second,
            12,
        )
        == 0
    )


def test_background_ignored():
    first = make_frame(2)
    second = first.copy()

    second[:, :200] = 255

    assert (
        result_changed_ratio(
            first,
            second,
            12,
        )
        == 0
    )


def test_score_change_detected():
    first = make_frame(2, score=20)
    second = make_frame(2, score=100)

    assert (
        result_changed_ratio(
            first,
            second,
            12,
        )
        > 0
    )


def test_star_change_detected():
    first = make_frame(1)
    second = make_frame(2)

    assert (
        result_changed_ratio(
            first,
            second,
            12,
        )
        > 0
    )


def test_dimension_mismatch():
    first = np.zeros(
        (10, 10, 3),
        dtype=np.uint8,
    )

    second = np.zeros(
        (20, 20, 3),
        dtype=np.uint8,
    )

    with pytest.raises(ValueError):
        changed_ratio(first, second, 12)


def test_stable_results():
    clock = FakeClock()

    frame = make_frame(2)

    result = ResultStabilizer().wait(
        lambda: frame,
        is_victory=lambda _: True,
        clock=clock,
        sleeper=clock.sleep,
    )

    assert result.elapsed_seconds >= 3
    assert result.consecutive_stable >= 6
    assert result.changed_ratio == 0


def test_empty_stars_never_accepted():
    clock = FakeClock()

    frame = make_frame(0)

    stabilizer = ResultStabilizer(
        ResultStabilityConfig(
            min_wait=0,
            timeout=2,
        )
    )

    with pytest.raises(TimeoutError):
        stabilizer.wait(
            lambda: frame,
            is_victory=lambda _: True,
            clock=clock,
            sleeper=clock.sleep,
        )


def test_animation_then_stability():
    clock = FakeClock()

    empty = make_frame(0)
    one = make_frame(1)
    two = make_frame(2)

    def capture():
        if clock.time < 1:
            return empty

        if clock.time < 2:
            return one

        return two

    result = ResultStabilizer().wait(
        capture,
        is_victory=lambda _: True,
        clock=clock,
        sleeper=clock.sleep,
    )

    assert result.star_coverages[0] >= 0.10
    assert result.star_coverages[1] >= 0.10
    assert result.star_coverages[2] == 0
    assert result.elapsed_seconds >= 3


def test_continuous_score_animation():
    clock = FakeClock()

    def capture():
        return make_frame(
            2,
            score=40 if round(clock.time * 5) % 2 else 100,
        )

    stabilizer = ResultStabilizer(
        ResultStabilityConfig(
            min_wait=0,
            timeout=2,
        )
    )

    with pytest.raises(TimeoutError):
        stabilizer.wait(
            capture,
            is_victory=lambda _: True,
            clock=clock,
            sleeper=clock.sleep,
        )


def test_victory_disappears():
    clock = FakeClock()

    with pytest.raises(RuntimeError):
        ResultStabilizer().wait(
            lambda: make_frame(2),
            is_victory=lambda _: False,
            clock=clock,
            sleeper=clock.sleep,
        )


def test_sample_callback():
    clock = FakeClock()

    samples = []

    def callback(
        frame,
        elapsed,
        coverage,
        ratio,
        stable,
    ):
        samples.append((elapsed, coverage, ratio, stable))

    result = ResultStabilizer().wait(
        lambda: make_frame(3),
        is_victory=lambda _: True,
        clock=clock,
        sleeper=clock.sleep,
        on_sample=callback,
    )

    assert len(samples) == result.samples
    assert samples[-1][3] == result.consecutive_stable


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_wait": -1},
        {"min_wait": float("nan")},
        {"timeout": 1},
        {"poll_interval": 0},
        {"stable_frames": 1},
        {"pixel_threshold": -1},
        {"pixel_threshold": 256},
        {"max_changed_ratio": -1},
        {"max_changed_ratio": 2},
        {"min_star_coverage": 0},
        {"min_star_coverage": 2},
    ],
)
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        ResultStabilityConfig(**kwargs)


def test_wait_for_completion_marker():
    clock = FakeClock()
    frame = make_frame(2)

    result = ResultStabilizer().wait(
        lambda: frame,
        is_victory=lambda _: True,
        is_complete=lambda _: clock.time >= 5.0,
        clock=clock,
        sleeper=clock.sleep,
    )

    assert result.elapsed_seconds >= 5.0
    assert result.consecutive_stable >= 6


def test_missing_completion_marker_times_out():
    clock = FakeClock()

    stabilizer = ResultStabilizer(
        ResultStabilityConfig(
            min_wait=0,
            timeout=2,
        )
    )

    with pytest.raises(TimeoutError):
        stabilizer.wait(
            lambda: make_frame(2),
            is_victory=lambda _: True,
            is_complete=lambda _: False,
            clock=clock,
            sleeper=clock.sleep,
        )


def test_completion_marker_disappearance_resets_stability():
    clock = FakeClock()
    frame = make_frame(2)

    config = ResultStabilityConfig(
        min_wait=0,
        timeout=10,
        poll_interval=0.2,
        stable_frames=6,
    )

    def is_complete(_):
        return clock.time < 0.8 or clock.time >= 2.0

    result = ResultStabilizer(config).wait(
        lambda: frame,
        is_victory=lambda _: True,
        is_complete=is_complete,
        clock=clock,
        sleeper=clock.sleep,
    )

    assert result.elapsed_seconds >= 3.0
    assert result.consecutive_stable >= 6


def test_transient_victory_detection_failure():
    clock = FakeClock()
    frame = make_frame(2)

    samples = 0

    def is_victory(_):
        nonlocal samples

        samples += 1

        return samples not in (4, 5, 6)

    result = ResultStabilizer().wait(
        lambda: frame,
        is_victory=is_victory,
        is_complete=lambda _: True,
        clock=clock,
        sleeper=clock.sleep,
    )

    assert result.consecutive_stable >= 6
    assert result.samples >= 10


def test_persistent_victory_detection_failure():
    clock = FakeClock()
    frame = make_frame(2)

    config = ResultStabilityConfig(
        max_missing_frames=2,
    )

    with pytest.raises(RuntimeError):
        ResultStabilizer(config).wait(
            lambda: frame,
            is_victory=lambda _: False,
            clock=clock,
            sleeper=clock.sleep,
        )


@pytest.mark.parametrize(
    "value",
    [-1, -5, 1.5, True],
)
def test_invalid_missing_frame_budget(value):
    with pytest.raises(ValueError):
        ResultStabilityConfig(
            max_missing_frames=value,
        )
