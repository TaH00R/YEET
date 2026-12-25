import pytest

from yeet.physics.launch_model import (
    LaunchModel,
    LaunchModelKind,
)
from yeet.physics.shot_planner import (
    LaunchPositionModel,
    ShotDomain,
)
from yeet.physics.support_graph import build_support_graph
from yeet.planning.ability_exploration import (
    AbilityExplorationConfig,
    expand_ability_launches,
    generate_launch_grid,
)
from yeet.planning.ability_planner import (
    AbilityPlanningResult,
    rank_ability_launches,
)
from yeet.planning.ability_search import AbilitySearchConfig
from yeet.planning.candidate import ShotCandidate
from yeet.planning.ranking import RankingResult, rank_shots
from yeet.world.abilities import BirdAbility
from yeet.world.entities import (
    EntityObservation,
    Pig,
    PigVariant,
)
from yeet.world.geometry import (
    BoundingBox,
    Point,
    SlingshotCoordinates,
)

LAUNCH = LaunchModel(
    LaunchModelKind.LINEAR,
    2.0,
    2.0,
)

POSITION = LaunchPositionModel(
    (0.0, 0.0, 0.0),
    (0.0, 0.0, 0.0),
    100.0,
)

COORDINATES = SlingshotCoordinates(
    Point(0, 100),
    1.0,
)

DOMAIN = ShotDomain(
    minimum_distance=50.0,
    maximum_distance=50.0,
    minimum_angle=0.0,
    maximum_angle=0.0,
)

SEARCH = AbilitySearchConfig(
    duration=3.0,
)


def make_graph():
    bbox = BoundingBox(150, 103, 4, 4)

    pig = Pig(
        EntityObservation(
            1,
            bbox.center,
            bbox,
            1.0,
        ),
        PigVariant.SMALL,
    )

    return build_support_graph(
        (),
        (pig,),
        ground_y=200,
    )


def explore(
    ability=BirdAbility.ACCELERATE,
    ranking=None,
    shortlist=None,
    domain=DOMAIN,
):
    return expand_ability_launches(
        shortlist or AbilityPlanningResult((), 0),
        ranking or RankingResult(()),
        make_graph(),
        COORDINATES,
        LAUNCH,
        POSITION,
        ability,
        gravity=10.0,
        ground_y=200.0,
        projectile_mass=100.0,
        domain=domain,
        config=SEARCH,
    )


def test_default_grid():
    grid = generate_launch_grid(
        ShotDomain(),
        AbilityExplorationConfig(),
    )

    assert len(grid) == 15
    assert len(set(grid)) == 15


def test_degenerate_grid():
    grid = generate_launch_grid(
        DOMAIN,
        AbilityExplorationConfig(),
    )

    assert grid == ((50.0, 0.0),)


def test_empty_shortlist_can_explore():
    result = explore()

    assert len(result.explored) == 1
    assert result.best is not None
    assert result.best_source == "exploration"


def test_ability_exclusive_launch():
    result = explore()

    assert result.best is not None
    assert result.best.search.baseline.evaluation.reward == 0
    assert result.best.search.uses_ability
    assert result.best.best.evaluation.reward > 0
    assert result.ability_exclusive


def test_ordinary_candidate_preserved():
    result = explore()

    launch = result.best

    assert launch is not None
    assert launch.candidate.target_id is None
    assert launch.best.evaluation.impacts


@pytest.mark.parametrize(
    "ability",
    [
        BirdAbility.NONE,
        BirdAbility.UNKNOWN,
        BirdAbility.TARGETED_DASH,
        BirdAbility.LOOP,
    ],
)
def test_unsupported_ability_does_not_explore(ability):
    result = explore(ability=ability)

    assert not result.explored
    assert result.best is None


def test_existing_launch_not_duplicated():
    candidate = ShotCandidate(
        candidate_id=10,
        pullback_distance=50.0,
        pullback_angle=0.0,
        projectile_mass=100.0,
        impact_speed=100.0,
        flight_time=1.0,
        target_id=None,
    )

    graph = make_graph()

    ranking = rank_shots(
        graph,
        (candidate,),
        ground_y=200.0,
        gravity=10.0,
    )

    shortlist = rank_ability_launches(
        ranking,
        graph,
        COORDINATES,
        LAUNCH,
        POSITION,
        BirdAbility.ACCELERATE,
        gravity=10.0,
        ground_y=200.0,
        config=SEARCH,
    )

    result = explore(
        ranking=ranking,
        shortlist=shortlist,
    )

    assert result.duplicates == 1
    assert not result.explored
    assert result.best_source == "shortlist"
    assert result.combined == shortlist


def test_exploration_prediction_count():
    result = explore()

    assert result.attempted_predictions == sum(
        launch.search.attempted for launch in result.explored
    )


def test_deterministic_exploration():
    assert explore() == explore()


@pytest.mark.parametrize(
    ("distance_samples", "angle_samples"),
    [
        (0, 5),
        (3, 1),
        (16, 16),
        (True, 5),
    ],
)
def test_invalid_exploration_config(
    distance_samples,
    angle_samples,
):
    with pytest.raises(ValueError):
        AbilityExplorationConfig(
            distance_samples=distance_samples,
            angle_samples=angle_samples,
        )
