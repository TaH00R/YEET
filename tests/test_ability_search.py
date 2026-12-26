import pytest

from yeet.physics.projectile import Projectile
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_search import (
    AbilitySearchConfig,
    evenly_spaced,
    search_activation,
)
from yeet.world.abilities import BirdAbility
from yeet.world.entities import EntityObservation, Pig, PigVariant
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)

COORDINATES = SlingshotCoordinates(
    Point(0, 100),
    1.0,
)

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


def search(
    ability,
    pigs=(),
    config=None,
    projectile=PROJECTILE,
):
    graph = build_support_graph(
        (),
        pigs,
        ground_y=200,
    )

    return search_activation(
        projectile,
        ability,
        graph,
        COORDINATES,
        ground_y=200,
        projectile_mass=100.0,
        config=config or AbilitySearchConfig(duration=3.0),
    )


def test_evenly_spaced():
    assert evenly_spaced(
        0.0,
        1.0,
        5,
    ) == pytest.approx((0.0, 0.25, 0.5, 0.75, 1.0))


def test_single_time_interval():
    assert evenly_spaced(0.5, 0.5, 10) == (0.5,)


def test_empty_time_interval():
    assert evenly_spaced(1.0, 0.5, 10) == ()


@pytest.mark.parametrize(
    "ability",
    [
        BirdAbility.NONE,
        BirdAbility.UNKNOWN,
        BirdAbility.TARGETED_DASH,
        BirdAbility.LOOP,
    ],
)
def test_unsupported_ability_uses_baseline(ability):
    result = search(ability)

    assert not result.uses_ability
    assert result.activation_time is None
    assert result.evaluated == 1
    assert result.attempted == 1


def test_acceleration_search():
    result = search(
        BirdAbility.ACCELERATE,
        pigs=(make_pig(1, 90, 100),),
    )

    assert result.evaluated > 1
    assert result.best.score >= result.baseline.score
    assert result.gain >= 0


def test_search_retains_baseline():
    result = search(
        BirdAbility.ACCELERATE,
    )

    assert result.baseline in result.candidates


def test_no_target_no_activation():
    result = search(
        BirdAbility.ACCELERATE,
    )

    assert not result.uses_ability
    assert result.gain == 0


def test_no_duplicate_activation_times():
    result = search(
        BirdAbility.SPLIT,
    )

    times = [
        round(candidate.activation_time, 10)
        for candidate in result.candidates
        if candidate.activation_time is not None
    ]

    assert len(times) == len(set(times))


def test_activation_precedes_collision():
    result = search(
        BirdAbility.ACCELERATE,
        pigs=(make_pig(1, 90, 100),),
    )

    deadline = result.baseline.evaluation.flight_time

    for candidate in result.candidates:
        if candidate.activation_time is not None:
            assert candidate.activation_time < deadline


def test_insufficient_activation_window():
    result = search(
        BirdAbility.ACCELERATE,
        pigs=(make_pig(1, 5, 95),),
    )

    assert result.evaluated == 1
    assert not result.uses_ability


def test_refinement_search_budget():
    config = AbilitySearchConfig(
        duration=3.0,
        coarse_samples=8,
        refinement_samples=5,
        refinement_rounds=2,
    )

    result = search(
        BirdAbility.SPLIT,
        config=config,
    )

    assert result.attempted <= 1 + 8 + 5 * 2


def test_candidate_accounting():
    result = search(
        BirdAbility.SPLIT,
    )

    assert result.attempted == (result.evaluated + result.rejected)


def test_area_weight_disabled_by_default():
    result = search(
        BirdAbility.EXPLODE,
        pigs=(make_pig(1, 60, 95),),
    )

    assert all(candidate.area_score == 0 for candidate in result.candidates)


def test_area_effect_shadow_search():
    result = search(
        BirdAbility.EXPLODE,
        pigs=(make_pig(1, 100, 50),),
        config=AbilitySearchConfig(
            duration=3.0,
            area_weight=10000.0,
        ),
    )

    assert result.uses_ability
    assert result.activation_time is not None
    assert result.best.area_score > 0
    assert result.gain > 0


def test_deterministic_results():
    pigs = (make_pig(1, 90, 100),)

    first = search(
        BirdAbility.ACCELERATE,
        pigs,
    )

    second = search(
        BirdAbility.ACCELERATE,
        pigs,
    )

    assert first == second


def test_candidates_sorted_by_score():
    result = search(
        BirdAbility.ACCELERATE,
        pigs=(make_pig(1, 90, 100),),
    )

    scores = [candidate.score for candidate in result.candidates]

    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("duration", 0.0),
        ("minimum_activation", -1.0),
        ("collision_margin", -1.0),
        ("coarse_samples", 1),
        ("refinement_samples", 0),
        ("refinement_rounds", -1),
        ("area_weight", -1.0),
        ("minimum_gain", float("nan")),
    ],
)
def test_invalid_search_configuration(parameter, value):
    with pytest.raises(ValueError):
        AbilitySearchConfig(**{parameter: value})


def test_shockwave_shadow_search():
    result = search(
        BirdAbility.SHOCKWAVE,
        pigs=(make_pig(1, 100, 50),),
        config=AbilitySearchConfig(
            duration=3.0,
            area_weight=10000.0,
        ),
    )

    assert result.uses_ability
    assert result.best.area_score > 0
    assert result.gain > 0


def test_resistance_aware_area_search():
    from yeet.physics.area_damage import AreaDamageConfig

    result = search(
        BirdAbility.EXPLODE,
        pigs=(make_pig(1, 100, 50),),
        config=AbilitySearchConfig(
            duration=3.0,
            area_damage_config=AreaDamageConfig(
                explosion_budget=20000.0,
            ),
        ),
    )

    assert result.uses_ability
    assert result.best.area_damage is not None
    assert result.best.area_score > 0
    assert result.gain > 0
    assert not result.best.evaluation.eliminated_pigs


def test_conflicting_area_scoring_modes_rejected():
    from yeet.physics.area_damage import AreaDamageConfig

    with pytest.raises(ValueError):
        AbilitySearchConfig(
            area_weight=100.0,
            area_damage_config=AreaDamageConfig(
                explosion_budget=20000.0,
            ),
        )


def test_activation_stays_within_the_latest_time():
    pigs = (make_pig(1, 190, 60, 80),)

    def latest(**options):
        result = search(
            BirdAbility.SPLIT,
            pigs,
            AbilitySearchConfig(duration=3.0, **options),
        )

        return max(
            candidate.activation_time
            for candidate in result.candidates
            if candidate.activated
        )

    assert latest() > 1.0
    assert latest(maximum_activation=1.0) <= 1.0


@pytest.mark.parametrize("maximum", [0.0, 6.0])
def test_invalid_latest_activation_is_rejected(maximum):
    with pytest.raises(ValueError):
        AbilitySearchConfig(duration=5.0, maximum_activation=maximum)
