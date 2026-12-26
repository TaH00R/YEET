from dataclasses import replace

import pytest

from yeet.physics.launch_model import LaunchModel, LaunchModelKind
from yeet.physics.shot_planner import LaunchPositionModel
from yeet.planning.world_planner import (
    WorldPlanner,
    WorldPlannerConfig,
    select_blocks,
)
from yeet.world.abilities import BirdSpecies, default_ability
from yeet.world.entities import (
    Bird,
    BirdStatus,
    Block,
    EntityObservation,
    Material,
    ObjectShape,
    Pig,
    Slingshot,
)
from yeet.world.geometry import BoundingBox, FrameSize, Point
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)


def observation(identifier, x, y, width, height, score=1.0):
    bbox = BoundingBox(x, y, width, height)

    return EntityObservation(
        identifier,
        bbox.center,
        bbox,
        score,
    )


@pytest.fixture
def launch_model():
    return LaunchModel(
        LaunchModelKind.LINEAR,
        10.0,
        10.0,
    )


@pytest.fixture
def position_model():
    return LaunchPositionModel(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        60.0,
    )


@pytest.fixture
def planner(launch_model, position_model):
    return WorldPlanner(
        launch_model,
        position_model,
        gravity=233.456866,
    )


@pytest.fixture
def empty_world():
    return WorldState(
        frame_id=1,
        timestamp=1.0,
        frame_size=FrameSize(1920, 1080),
        phase=WorldPhase.PLAYING,
    )


def test_missing_entities_rejected(planner, empty_world):
    with pytest.raises(ValueError, match="not ready"):
        planner.plan(empty_world, ground_y=850)


def test_empty_block_selection(empty_world):
    assert (
        select_blocks(
            empty_world,
            WorldPlannerConfig(),
        )
        == ()
    )


def test_no_slingshot_block_selection(empty_world):
    block = Block(
        observation(1, 800, 600, 20, 100),
        Material.WOOD,
        ObjectShape.RECTANGLE,
    )

    pig = Pig(observation(2, 900, 700, 20, 20))

    state = replace(
        empty_world,
        blocks=(block,),
        pigs=(pig,),
        coverage=PerceptionCoverage(
            blocks=ObservationCoverage.PARTIAL,
            pigs=ObservationCoverage.PARTIAL,
        ),
    )

    assert (
        select_blocks(
            state,
            WorldPlannerConfig(),
        )
        == ()
    )


@pytest.mark.parametrize(
    "gravity",
    [0.0, -1.0, float("nan"), float("inf")],
)
def test_invalid_gravity(
    launch_model,
    position_model,
    gravity,
):
    with pytest.raises(ValueError):
        WorldPlanner(
            launch_model,
            position_model,
            gravity,
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_block_score": -1},
        {"min_block_score": 1.1},
        {"structure_margin": 0},
        {"structure_margin": 1.1},
        {"max_blocks": 0},
        {"projectile_mass": 0},
        {"projectile_mass": float("nan")},
        {"min_radius": 0},
        {"max_radius": 1},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WorldPlannerConfig(**kwargs)


def test_default_configuration():
    config = WorldPlannerConfig()

    assert config.projectile_mass > 0
    assert config.max_blocks > 0
    assert config.min_radius <= config.max_radius


@pytest.mark.parametrize(
    ("scaled", "width", "species", "expected"),
    [
        (False, 14, BirdSpecies.RED, 10.0),
        (True, 14, BirdSpecies.RED, 2.5),
        (True, 28, BirdSpecies.RED, 10.0),
        (True, 14, BirdSpecies.BLUES, 1.6),
        (True, 20, BirdSpecies.BLUES, 1.6),
    ],
)
def test_projectile_mass_follows_bird_size(
    launch_model,
    position_model,
    empty_world,
    scaled,
    width,
    species,
    expected,
):
    state = replace(
        empty_world,
        birds=(
            Bird(
                observation(1, 300, 600, width, width),
                species,
                default_ability(species),
                status=BirdStatus.LOADED,
            ),
        ),
        pigs=(Pig(observation(2, 900, 700, 40, 40)),),
        slingshot=Slingshot(
            BoundingBox(290, 600, 40, 100),
            Point(310, 610),
            1.0,
            0.9,
            "test",
        ),
        coverage=PerceptionCoverage(
            birds=ObservationCoverage.PARTIAL,
            pigs=ObservationCoverage.PARTIAL,
        ),
    )
    planner = WorldPlanner(
        launch_model,
        position_model,
        gravity=233.456866,
        config=WorldPlannerConfig(scale_projectile_mass=scaled),
    )

    result = planner.plan(state, ground_y=850)

    assert result.projectile_mass == pytest.approx(expected)
    assert result.radius <= (7.5 if species is BirdSpecies.BLUES else width / 2)
