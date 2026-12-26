from math import hypot

import pytest

from yeet.physics.ability_prediction import predict_ability
from yeet.physics.collision import CollisionBox, CollisionScene
from yeet.physics.projectile import Projectile
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_evaluation import (
    evaluate_ability,
    trace_flight,
)
from yeet.world.abilities import BirdAbility
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    PigVariant,
)
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)

COORDINATES = SlingshotCoordinates(
    origin=Point(0, 100),
    scale=1.0,
)

GROUND = 200.0

PROJECTILE = Projectile(
    Point(0, 0),
    Point(100, 0),
    10.0,
)


def make_pig(identifier, x, y, size=20):
    bbox = BoundingBox(x, y, size, size)

    return Pig(
        EntityObservation(
            identifier,
            bbox.center,
            bbox,
            1.0,
        ),
        PigVariant.SMALL,
    )


def evaluate(
    ability,
    activation=None,
    pigs=(),
    projectile=PROJECTILE,
    **kwargs,
):
    graph = build_support_graph(
        (),
        pigs,
        ground_y=GROUND,
    )

    options = {
        "ground_y": GROUND,
        "projectile_mass": 100.0,
        "duration": 3.0,
    }

    options.update(kwargs)

    return evaluate_ability(
        predict_ability(
            projectile,
            ability,
            activation,
        ),
        graph,
        COORDINATES,
        **options,
    )


def test_ordinary_impact():
    result = evaluate(
        BirdAbility.NONE,
        pigs=(make_pig(1, 90, 100),),
    )

    assert len(result.impacts) == 1
    assert result.impacts[0].target_id == 1
    assert result.impacts[0].time == pytest.approx(0.9)


def test_activation_blocked_by_collision():
    result = evaluate(
        BirdAbility.ACCELERATE,
        1.0,
        pigs=(make_pig(1, 40, 95),),
    )

    assert result.blocked_before_activation
    assert not result.activation_reached
    assert len(result.impacts) == 1
    assert result.impacts[0].branch == "initial"


def test_activation_before_collision():
    result = evaluate(
        BirdAbility.ACCELERATE,
        0.2,
        pigs=(make_pig(1, 90, 100),),
    )

    assert result.activation_reached
    assert not result.blocked_before_activation
    assert len(result.impacts) == 1
    assert result.impacts[0].time > 0.2
    assert result.impacts[0].time < 0.9


def test_absolute_impact_time():
    result = evaluate(
        BirdAbility.ACCELERATE,
        0.2,
        pigs=(make_pig(1, 90, 100),),
    )

    expected = 0.2 + 70 / (690 * 100 / hypot(100, 2))

    assert result.impacts[0].time == pytest.approx(expected)


def test_no_hit():
    result = evaluate(
        BirdAbility.NONE,
    )

    assert not result.impacts
    assert result.reward == 0
    assert not result.productive


def test_split_does_not_duplicate_mass():
    result = evaluate(
        BirdAbility.SPLIT,
        0.2,
        pigs=(make_pig(1, 30, 80, 60),),
    )

    assert len(result.impacts) == 3
    assert sum(impact.mass for impact in result.impacts) == pytest.approx(100.0)


def test_split_unique_eliminations():
    result = evaluate(
        BirdAbility.SPLIT,
        0.2,
        pigs=(make_pig(1, 30, 80, 60),),
        projectile_mass=10000.0,
    )

    assert len(result.eliminated_pigs) <= 1
    assert result.reward <= 5000.0


def test_explosion_no_post_activation_flight():
    result = evaluate(
        BirdAbility.EXPLODE,
        0.5,
    )

    assert result.activation_reached
    assert len(result.effects) == 1
    assert not result.impacts
    assert result.flight_time == pytest.approx(0.5)


def test_area_effect_influence():
    result = evaluate(
        BirdAbility.EXPLODE,
        0.5,
        pigs=(
            make_pig(1, 60, 95),
            make_pig(2, 300, 95),
        ),
    )

    influence = dict(result.area_influence)

    assert 0 < influence[1] <= 1
    assert 2 not in influence


def test_area_effect_not_counted_as_verified_damage():
    result = evaluate(
        BirdAbility.EXPLODE,
        0.5,
        pigs=(make_pig(1, 60, 95),),
    )

    assert result.area_influence
    assert not result.eliminated_pigs
    assert result.reward == 0


def test_blocked_explosion_has_no_effect():
    result = evaluate(
        BirdAbility.EXPLODE,
        1.0,
        pigs=(make_pig(1, 40, 95),),
    )

    assert result.blocked_before_activation
    assert not result.effects
    assert not result.area_influence


def test_bubble_effect_requires_contact():
    result = evaluate(
        BirdAbility.BUBBLE_LIFT,
        0.2,
    )

    assert result.activation_reached
    assert not result.effects


def test_bubble_effect_at_impact():
    result = evaluate(
        BirdAbility.BUBBLE_LIFT,
        0.2,
        pigs=(make_pig(1, 90, 100),),
    )

    assert len(result.effects) == 1

    effect = result.effects[0]
    impact = result.impacts[0]

    assert effect.center == impact.collision.position
    assert effect.time == pytest.approx(impact.time)


def test_ground_terminates_flight():
    projectile = Projectile(
        Point(0, 10),
        Point(100, 0),
        10.0,
    )

    result = trace_flight(
        projectile,
        CollisionScene(()),
        10.0,
        0.0,
    )

    assert result.grounded
    assert result.time == pytest.approx(2**0.5)


def test_ground_accounts_for_radius():
    projectile = Projectile(
        Point(0, 10),
        Point(100, 0),
        10.0,
    )

    result = trace_flight(
        projectile,
        CollisionScene((), radius=5.0),
        10.0,
        0.0,
    )

    assert result.grounded
    assert result.time == pytest.approx(1.0)


def test_collision_before_ground():
    projectile = Projectile(
        Point(0, 10),
        Point(100, 0),
        10.0,
    )

    obstacle = CollisionBox(
        "1",
        Point(40, 0),
        Point(60, 20),
    )

    result = trace_flight(
        projectile,
        CollisionScene((obstacle,)),
        10.0,
        0.0,
    )

    assert not result.grounded
    assert result.collision is not None
    assert result.time == pytest.approx(0.4)


def test_activation_blocked_by_ground():
    projectile = Projectile(
        Point(0, -90),
        Point(100, -10),
        10.0,
    )

    result = evaluate(
        BirdAbility.EXPLODE,
        2.0,
        projectile=projectile,
    )

    assert result.blocked_before_activation
    assert not result.activation_reached
    assert not result.effects


def test_activation_after_duration_rejected():
    with pytest.raises(ValueError):
        evaluate(
            BirdAbility.ACCELERATE,
            4.0,
            duration=3.0,
        )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("projectile_mass", 0.0),
        ("projectile_mass", float("nan")),
        ("radius", -1.0),
        ("duration", 0.0),
        ("ground_y", float("inf")),
    ],
)
def test_invalid_parameters(parameter, value):
    with pytest.raises(ValueError):
        evaluate(
            BirdAbility.NONE,
            **{parameter: value},
        )


def test_block_guarding_a_pig_is_preferred_like_an_ordinary_shot():
    fast = Projectile(Point(0, 0), Point(450, 0), 10.0)

    def utility(pig_x):
        graph = build_support_graph(
            [
                Block(
                    EntityObservation(
                        1,
                        Point(200, 105),
                        BoundingBox(190, 95, 20, 20),
                        1.0,
                    ),
                    Material.WOOD,
                    ObjectShape.RECTANGLE,
                )
            ],
            [make_pig(2, pig_x, 180)],
            ground_y=GROUND,
        )

        result = evaluate_ability(
            predict_ability(fast, BirdAbility.ACCELERATE, 0.1),
            graph,
            COORDINATES,
            ground_y=GROUND,
            projectile_mass=1000.0,
            duration=3.0,
        )

        assert result.destroyed_blocks == {1}
        assert not result.eliminated_pigs

        return result.utility

    assert utility(215) > utility(900)
