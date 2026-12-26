from types import SimpleNamespace

import pytest

from yeet.planning.selected_ability import (
    displaced_gain,
    expected_ability_utility,
    justifies_replacement,
    pig_shots_first,
    worthwhile_dash,
)


def search(baseline, best):
    return SimpleNamespace(gain=best - baseline, best=SimpleNamespace(score=best))


def test_recorded_split_cannot_displace_predicted_pig_kill():
    gain = displaced_gain(search(-72, 928), 4926)

    assert gain < 0
    assert expected_ability_utility(4926, gain) < 4926


def test_agreeing_models_keep_search_gain():
    assert displaced_gain(search(475, 975), 475) == pytest.approx(500)


def test_stronger_activation_remains_selectable():
    gain = displaced_gain(search(-72, 9800), 4926)

    assert expected_ability_utility(4926, gain) > 4926


@pytest.mark.parametrize(
    ("reward", "utility", "best", "expected"),
    [
        (5000, 4937, 5434, False),
        (5000, 4937, 9950, True),
        (500, 472, 5405, True),
    ],
)
def test_pig_kill_is_kept_unless_another_pig_is_gained(reward, utility, best, expected):
    selected = SimpleNamespace(reward=reward, utility=utility)

    assert justifies_replacement(search(utility, best), selected) is expected


def test_pig_shots_are_searched_before_blocks():
    shots = [
        SimpleNamespace(candidate=SimpleNamespace(target_id=target))
        for target in (7, 1, 8, 2)
    ]
    pigs = [SimpleNamespace(id=1), SimpleNamespace(id=2)]

    ordered = pig_shots_first(shots, pigs)

    assert [shot.candidate.target_id for shot in ordered] == [1, 2, 7, 8]


@pytest.mark.parametrize(
    ("reward", "utility", "best", "expected"),
    [
        (5000, 4940.0, 4942.6, False),
        (5000, 4940.0, 5440.0, False),
        (500, 1180.0, 1185.0, False),
        (500, 1180.0, 1430.0, True),
        (500, 1180.0, 5400.0, True),
    ],
)
def test_dash_needs_a_real_gain(reward, utility, best, expected):
    selected = SimpleNamespace(reward=reward, utility=utility)

    assert worthwhile_dash(search(utility, best), selected) is expected
