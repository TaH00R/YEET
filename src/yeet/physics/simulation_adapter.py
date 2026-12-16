from dataclasses import dataclass
from math import cos, radians, sin

from yeet.physics.materials import estimate_mass, properties_for
from yeet.physics.rigid_body import BodyShape, RigidBody
from yeet.physics.simulation import SimulationWorld
from yeet.physics.simulation_config import SimulationConfig
from yeet.physics.terrain import flat_ground
from yeet.physics.vector import Vec2
from yeet.world.entities import Block, Pig
from yeet.world.geometry import Point

PROJECTILE_ID = -1000000
GROUND_ID = -1000001


@dataclass(frozen=True, slots=True)
class SimulationScene:
    bodies: tuple[RigidBody, ...]
    entities: dict
    pig_ids: frozenset[int]
    block_ids: frozenset[int]

    def create_world(self, config):
        return SimulationWorld(self.bodies, config)


def relative_position(point, anchor):
    return Vec2(
        point.x - anchor.x,
        anchor.y - point.y,
    )


def entity_to_body(entity, anchor):
    width = float(entity.bbox.width)
    height = float(entity.bbox.height)

    position = relative_position(
        entity.bbox.center,
        anchor,
    )

    if isinstance(entity, Pig):
        diameter = min(width, height)

        return RigidBody(
            identifier=entity.id,
            shape=BodyShape.CIRCLE,
            position=position,
            mass=max(0.5, diameter**2 / 100),
            width=diameter,
            height=diameter,
            restitution=0.1,
            friction=0.6,
        )

    if not isinstance(entity, Block):
        raise TypeError("Unsupported simulation entity")

    properties = properties_for(entity.material)

    circular = entity.shape.value in {
        "circle",
        "circular",
        "round",
    }

    if circular:
        width = height = min(width, height)

    return RigidBody(
        identifier=entity.id,
        shape=(BodyShape.CIRCLE if circular else BodyShape.RECTANGLE),
        position=position,
        mass=estimate_mass(
            entity.material,
            width * height,
        ),
        width=width,
        height=height,
        restitution=properties.restitution,
        friction=0.6,
        static=not properties.destructible,
    )


def build_simulation_scene(
    state,
    blocks,
    ground_y,
):
    if state.slingshot is None:
        raise ValueError("Missing slingshot")

    anchor = state.slingshot.anchor

    entities = {entity.id: entity for entity in (*blocks, *state.pigs)}

    if len(entities) != len(blocks) + len(state.pigs):
        raise ValueError("Duplicate entity identifier")

    if PROJECTILE_ID in entities or GROUND_ID in entities:
        raise ValueError("Reserved simulation identifier")

    bodies = tuple(entity_to_body(entity, anchor) for entity in entities.values())

    ground = flat_ground(
        -anchor.x - 100,
        state.frame_size.width - anchor.x + 100,
        height=anchor.y - ground_y,
        identifier=GROUND_ID,
    )

    return SimulationScene(
        bodies=(*bodies, ground),
        entities=entities,
        pig_ids=frozenset(entity.id for entity in state.pigs),
        block_ids=frozenset(entity.id for entity in blocks),
    )


def projectile_body(
    candidate,
    launch_model,
    position_model,
    radius,
):
    angle = radians(candidate.pullback_angle)

    pullback = Point(
        candidate.pullback_distance * cos(angle),
        candidate.pullback_distance * sin(angle),
    )

    origin = position_model.predict(pullback)
    velocity = launch_model.predict(pullback)

    return RigidBody(
        identifier=PROJECTILE_ID,
        shape=BodyShape.CIRCLE,
        position=Vec2(origin.x, origin.y),
        velocity=Vec2(velocity.x, velocity.y),
        mass=candidate.projectile_mass,
        width=radius * 2,
        height=radius * 2,
        restitution=0.15,
        friction=0.5,
    )


def build_shot_world(
    scene,
    candidate,
    launch_model,
    position_model,
    radius,
    config=None,
):
    world = scene.create_world(config or SimulationConfig())

    world.add_body(
        projectile_body(
            candidate,
            launch_model,
            position_model,
            radius,
        )
    )

    return world
