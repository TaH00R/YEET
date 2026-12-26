import pytest

from yeet.planning.sequence_memory import plan_sequence, shot_records


def attempt(*shots, state="defeat", complete=True):
    return {
        "shots": [
            {
                "executed": True,
                "pig_count": pigs,
                "shot": {"distance": distance, "angle": angle},
            }
            for distance, angle, pigs in shots
        ],
        "result": {"state": state, "complete": complete},
    }


BEST = attempt((49, 63, 3), (63, 23, 2), (45, 53, 1))
OTHER = attempt((50, 66, 3), (33, 18, 2), (84, 39, 2))


def test_productive_shots_are_replayed():
    plan = plan_sequence([OTHER, BEST])

    assert [record.parameters for record in plan.prefix] == [(49, 63), (63, 23)]
    assert plan.tried == ((45, 53),)


def test_replay_follows_the_recorded_order():
    plan = plan_sequence([BEST])

    assert plan.replay(1).parameters == (49, 63)
    assert plan.replay(2).pigs_before == 2
    assert plan.replay(3) is None


def test_exhausted_prefix_falls_back_to_a_shorter_one():
    followups = [
        attempt((49, 63, 3), (63, 23, 2), (distance, 53, 1))
        for distance in (45, 55, 65)
    ]

    plan = plan_sequence(followups, patience=3)

    assert [record.parameters for record in plan.prefix] == [(49, 63)]
    assert plan.tried == ((63, 23),)


def test_unproductive_attempts_explore_openings():
    plan = plan_sequence([attempt((84, 30, 1), (80, 29, 1))])

    assert plan.prefix == ()
    assert plan.tried == ((84, 30),)


def test_victory_counts_the_last_pig_as_eliminated():
    records = shot_records(attempt((49, 63, 2), (63, 23, 1), state="victory"))

    assert [record.pigs_after for record in records] == [1, 0]


def test_unfinished_attempts_are_ignored():
    assert (
        plan_sequence([attempt((49, 63, 3), (63, 23, 2), complete=False)]).prefix == ()
    )
    assert plan_sequence([{"shots": [], "result": None}]).tried == ()


def test_invalid_patience():
    with pytest.raises(ValueError):
        plan_sequence([], patience=0)


def test_won_level_does_not_replay_a_wasted_shot():
    won = attempt((65, 63, 3), (57, 47, 3), (75, 24, 1), state="victory")

    plan = plan_sequence([won])

    assert plan.prefix == ()
    assert plan.tried == ((65, 63),)


def test_won_level_replays_only_openings_that_can_save_a_bird():
    won = attempt((83, 17, 4), (89, 22, 2), (72, 30, 1), state="victory")

    plan = plan_sequence([won])

    assert [record.parameters for record in plan.prefix] == [(83, 17)]
    assert plan.tried == ((89, 22),)


def test_one_bird_win_explores_new_openings():
    lost = attempt((89, 23, 5), (53, 56, 1))
    won = attempt((89, 23, 5), state="victory")

    assert plan_sequence([lost]).prefix
    assert plan_sequence([lost, won]).prefix == ()
