import numpy as np
import pytest

from yeet.control.ability_effects import verify_split_effect

BLUE = (200, 140, 60)
ORANGE = (20, 130, 240)


def draw(points):
    image = np.full((400, 500, 3), (230, 205, 150), dtype=np.uint8)

    for x, y in points:
        image[y - 4 : y + 5, x - 4 : x + 5] = BLUE
        image[y - 2 : y + 2, x - 2 : x + 2] = ORANGE

    return image


def sequence(slant):
    steps = [(0.0, []), (0.30, [(200, 200)])]

    for elapsed, x, half in ((0.45, 240, 14), (0.51, 256, 17), (0.57, 272, 20)):
        shift = round(half * slant)
        steps.append(
            (
                elapsed,
                [(x - shift, 200 - half), (x, 200), (x + shift, 200 + half)],
            )
        )

    frames = [draw(points) for _, points in steps]
    samples = [{"elapsed": elapsed, "expected": [240.0, 200.0]} for elapsed, _ in steps]

    return frames, samples


@pytest.mark.parametrize("slant", [0.0, 1.0])
def test_split_verified_at_any_supported_tilt(slant):
    frames, samples = sequence(slant)

    assert verify_split_effect(frames, samples, 0.9, [0.38, 0.40])["verified"]


def test_horizontal_spread_is_rejected():
    frames, samples = sequence(1.6)

    assert not verify_split_effect(frames, samples, 0.9, [0.38, 0.40])["verified"]


@pytest.mark.parametrize(("delay", "verified"), [(0.10, True), (0.30, False)])
def test_split_obscured_by_smoke(delay, verified):
    frames, samples = sequence(0.0)
    samples = [
        {**sample, "elapsed": sample["elapsed"] + delay * (index >= 2)}
        for index, sample in enumerate(samples)
    ]

    result = verify_split_effect(frames, samples, 0.9, [0.38, 0.40])

    assert result["verified"] is verified
