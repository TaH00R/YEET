from yeet.physics.pig_damage import predict_pig_damage
from yeet.world.entities import (
    EntityObservation,
    Pig,
    PigVariant,
)
from yeet.world.geometry import BoundingBox


def main():
    bbox = BoundingBox(0, 0, 10, 10)

    observation = EntityObservation(
        1,
        bbox.center,
        bbox,
        1.0,
    )

    for variant in PigVariant:
        pig = Pig(
            observation=observation,
            variant=variant,
        )

        print(f"\n========== {variant.value.upper()} ==========")

        for speed in (50, 100, 150, 200, 250, 300, 400, 500):
            result = predict_pig_damage(
                pig,
                projectile_mass=1,
                impact_speed=speed,
            )

            state = "ELIMINATED" if result.eliminated else "SURVIVES"

            print(
                f"Speed: {speed:3d} px/s | "
                f"Mass: {result.mass:.2f} | "
                f"Damage: {result.damage_ratio:7.3f} | "
                f"{state}"
            )


if __name__ == "__main__":
    main()
