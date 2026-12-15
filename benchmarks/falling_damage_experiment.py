from yeet.physics.falling import predict_falling_impact
from yeet.physics.secondary_damage import (
    predict_secondary_damage,
)
from yeet.physics.support_graph import build_support_graph
from yeet.world.entities import (
    Block,
    EntityObservation,
    Material,
    ObjectShape,
)
from yeet.world.geometry import BoundingBox


def make_block(identifier, y, material):
    bbox = BoundingBox(0, y, 10, 10)

    return Block(
        observation=EntityObservation(
            identifier,
            bbox.center,
            bbox,
            1.0,
        ),
        material=material,
        shape=ObjectShape.RECTANGLE,
    )


def main():
    gravity = 233.456866

    for material in (
        Material.ICE,
        Material.WOOD,
        Material.STONE,
    ):
        print(f"\n========== {material.value.upper()} ==========")

        for height in (25, 50, 100, 200, 400, 800):
            source = make_block(
                1,
                0,
                material,
            )

            target = make_block(
                2,
                height + 10,
                Material.WOOD,
            )

            graph = build_support_graph(
                [source, target],
                [],
                ground_y=height + 20,
            )

            impact = predict_falling_impact(
                graph,
                1,
                {2},
                height + 20,
                gravity,
            )

            result = predict_secondary_damage(
                graph,
                impact,
            )

            state = "DESTROYED" if result.destroyed else "INTACT"

            print(
                f"Height: {height:3d} px | "
                f"Speed: {impact.speed:7.2f} px/s | "
                f"Mass: {impact.mass:.2f} | "
                f"Energy: {impact.kinetic_energy:10.2f} | "
                f"Damage: {result.damage.damage_ratio:6.3f} | "
                f"{state}"
            )


if __name__ == "__main__":
    main()
