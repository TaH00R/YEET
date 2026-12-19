from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from yeet.planning import contextual_memory
from yeet.planning.candidate import ShotCandidate
from yeet.planning.contextual_memory import (
    ContextualShotMemory,
    ShotAction,
    ShotExperience,
    ShotFeedback,
)
from yeet.planning.evaluation import ShotEvaluation
from yeet.planning.world_shadow import WorldShadow, rank_shadow, scene_from_world
from yeet.world.abilities import BirdSpecies, default_ability
from yeet.world.entities import Bird, BirdStatus, EntityObservation, Pig, Slingshot
from yeet.world.geometry import BoundingBox, FrameSize
from yeet.world.state import (
    ObservationCoverage,
    PerceptionCoverage,
    WorldPhase,
    WorldState,
)


def observation(identifier, x, y):
    bbox = BoundingBox(x, y, 20, 20)
    return EntityObservation(identifier, bbox.center, bbox, 0.95)


def world():
    sling = BoundingBox(90, 150, 20, 80)
    return WorldState(
        1,
        1.0,
        FrameSize(800, 600),
        WorldPhase.PLAYING,
        birds=(
            Bird(
                observation(1, 90, 140),
                BirdSpecies.RED,
                default_ability(BirdSpecies.RED),
                status=BirdStatus.LOADED,
            ),
        ),
        pigs=(Pig(observation(2, 400, 200)),),
        slingshot=Slingshot(sling, sling.center, 1.0, 0.99, "test"),
        coverage=PerceptionCoverage(
            ObservationCoverage.PARTIAL,
            ObservationCoverage.PARTIAL,
            ObservationCoverage.PARTIAL,
        ),
    )


def evaluation(identifier, angle, utility):
    return ShotEvaluation(
        ShotCandidate(identifier, 60, angle, 1, 100, 1, 2),
        None,
        1,
        0,
        0,
        0,
        0,
        False,
        utility,
        utility,
    )


class TestWorldShadow(TestCase):
    def test_partial_inventory_and_confirmation(self):
        state = world()
        shadow = WorldShadow("004", state)
        self.assertEqual(shadow.to_dict()["inventory_source"], "provisional")
        self.assertEqual(shadow.to_dict()["visible_pigs"], 0)
        shadow.observe(replace(state, frame_id=2, timestamp=2.0))
        self.assertEqual(shadow.to_dict()["visible_pigs"], 1)
        shadow.observe(replace(state, frame_id=3, timestamp=3.0, pigs=()))
        self.assertEqual(shadow.to_dict()["hidden"], 1)
        self.assertEqual(shadow.inventory.snapshot().available_count, 1)

    def test_duplicate_frame_rejected(self):
        state = world()
        shadow = WorldShadow("004", state)
        with self.assertRaises(ValueError):
            shadow.observe(state)

    def test_camera_change_rejected(self):
        state = world()
        shadow = WorldShadow("004", state)
        changed = replace(
            state,
            frame_id=2,
            timestamp=2.0,
            slingshot=replace(state.slingshot, scale=1.2),
        )
        with self.assertRaises(ValueError):
            shadow.observe(changed)

    def test_operator_inventory(self):
        shadow = WorldShadow("004", world(), available=4)
        self.assertEqual(shadow.scene.available_birds, 4)
        self.assertEqual(shadow.to_dict()["inventory_source"], "operator")

    def test_scene_coordinates(self):
        state = world()
        scene = scene_from_world(state, "004", 1)
        self.assertEqual(scene.pigs[0].position.x, 310)
        self.assertEqual(scene.pigs[0].position.y, 20)

    def test_batch_equivalence_and_reuse(self):
        scene = scene_from_world(world(), "004", 1)
        memory = ContextualShotMemory()
        action = ShotAction(60, 35, "red")
        for index in range(10):
            memory.record(ShotExperience(str(index), scene, action, ShotFeedback()))
        actions = (action, ShotAction(60, 36, "red"), ShotAction(60, 65, "red"))
        expected = tuple(memory.assess(scene, item) for item in actions)
        with patch.object(
            contextual_memory, "compare_states", wraps=contextual_memory.compare_states
        ) as compare:
            self.assertEqual(memory.assess_many(scene, actions), expected)
            self.assertEqual(compare.call_count, 1)

    def test_memory_changes_shadow_rank_only(self):
        scene = scene_from_world(world(), "004", 1)
        memory = ContextualShotMemory()
        first, second = evaluation(1, 35, 5000), evaluation(2, 65, 4900)
        self.assertEqual(rank_shadow(scene, (first, second), memory)[0].candidate_id, 1)
        memory.record(
            ShotExperience("failed", scene, ShotAction(60, 35, "red"), ShotFeedback())
        )
        self.assertEqual(rank_shadow(scene, (first, second), memory)[0].candidate_id, 2)
        self.assertEqual(first.utility, 5000)
