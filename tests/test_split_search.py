from math import cos, radians, sin
from types import SimpleNamespace

import pytest

from yeet.physics.ability_prediction import predict_ability
from yeet.physics.launch_model import LaunchModel, LaunchModelKind
from yeet.physics.projectile import Projectile
from yeet.physics.shot_planner import LaunchPositionModel, ShotDomain
from yeet.planning.split_search import SplitSearchConfig, propose_split_launches
from yeet.world.abilities import BirdAbility
from yeet.world.entities import BoundingBox, EntityObservation, Pig
from yeet.world.geometry import Point, SlingshotCoordinates

GRAVITY = 233.45686614895263


def pig(x):
    box = BoundingBox(x, 600, 60, 60)

    return Pig(EntityObservation(1, box.center, box, 0.9))


@pytest.fixture
def planner():
    return SimpleNamespace(
        launch_model=LaunchModel(LaunchModelKind.SATURATING, 8.88, 8.88, 542.0),
        position_model=LaunchPositionModel((-1.0, 0.0, 0.0), (0.0, -1.0, 0.0), 61.0),
        gravity=GRAVITY,
        domain=ShotDomain(),
    )


def propose(planner, pigs, **options):
    return propose_split_launches(
        planner,
        pigs,
        SlingshotCoordinates(origin=Point(300, 500), scale=1.0),
        7.5,
        minimum_activation=0.35,
        maximum_activation=1.5,
        **options,
    )


def hits(planner, parameters, target, time):
    distance, angle = parameters
    pullback = Point(
        distance * cos(radians(angle)),
        distance * sin(radians(angle)),
    )
    projectile = Projectile(
        planner.position_model.predict(pullback),
        planner.launch_model.predict(pullback),
        GRAVITY,
    )
    left = target.bbox.x - 300 - 7.5
    right = left + target.bbox.width + 15
    count = 0

    for branch in predict_ability(projectile, BirdAbility.SPLIT, time).branches:
        moment = time

        while branch.position_at(moment).y > -130:
            moment += 0.002

        count += left <= branch.position_at(moment).x <= right

    return count


def test_proposals_converge_on_one_pig(planner):
    target = pig(900)
    proposals = propose(planner, (target,))

    assert proposals

    best = max(
        hits(planner, proposals[0], target, 0.35 + 0.05 * step) for step in range(24)
    )

    assert best >= 2


def test_proposals_are_bounded(planner):
    config = SplitSearchConfig(max_proposals=3)

    assert len(propose(planner, (pig(900),), config=config)) <= 3


def test_unreachable_pig_yields_no_proposals(planner):
    assert propose(planner, (pig(6000),)) == ()


def test_no_pigs_yields_no_proposals(planner):
    assert propose(planner, ()) == ()
