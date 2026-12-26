import pytest

from yeet.planning.selected_ability import expected_ability_utility


@pytest.mark.parametrize(
    ("ordinary", "gain", "probability", "expected"),
    [
        (5000, 1000, 0.5, 5500),
        (500, 500, 0.5, 750),
        (0, 10000, 0.5, 5000),
        (5000, 1000, 0, 5000),
        (5000, 1000, 1, 6000),
    ],
)
def test_expected_utility(
    ordinary,
    gain,
    probability,
    expected,
):
    assert expected_ability_utility(
        ordinary,
        gain,
        activation_probability=probability,
    ) == pytest.approx(expected)


def test_weak_ability_cannot_replace_strong_ordinary():
    assert expected_ability_utility(475, 481) < 4926


def test_ability_exclusive_launch_can_win():
    assert expected_ability_utility(0, 12000) > 4926


@pytest.mark.parametrize(
    "probability",
    [-1, 1.5, float("nan"), float("inf")],
)
def test_invalid_probability(probability):
    with pytest.raises(ValueError):
        expected_ability_utility(
            5000,
            1000,
            activation_probability=probability,
        )


def test_nonfinite_gain():
    with pytest.raises(ValueError):
        expected_ability_utility(5000, float("nan"))
