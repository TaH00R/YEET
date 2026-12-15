from yeet.physics.damage import predict_damage
from yeet.world.entities import Material


def main():
    materials = (
        Material.ICE,
        Material.WOOD,
        Material.STONE,
        Material.TNT,
        Material.TERRAIN,
    )

    speeds = (100, 200, 300, 400, 500, 600, 700)

    for material in materials:
        print(f"\n========== {material.value.upper()} ==========")

        for speed in speeds:
            result = predict_damage(
                material=material,
                target_area=100,
                projectile_mass=1,
                impact_speed=speed,
            )

            state = (
                "DETONATED"
                if result.detonated
                else "DESTROYED"
                if result.destroyed
                else "INTACT"
            )

            print(
                f"Speed: {speed:3d} px/s | "
                f"Mass: {result.target_mass:.2f} | "
                f"Damage: {result.damage_ratio:7.3f} | "
                f"Target velocity: "
                f"{result.impact.target_velocity:7.2f} | "
                f"{state}"
            )


if __name__ == "__main__":
    main()
