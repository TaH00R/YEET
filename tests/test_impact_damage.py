import pytest

from yeet.physics.damage import predict_damage
from yeet.physics.impact import solve_impact
from yeet.physics.materials import (
    estimate_mass,
    properties_for,
)
from yeet.world.entities import Material


def test_all_materials_supported():
    for material in Material:
        assert properties_for(material).density > 0


def test_material_mass():
    assert estimate_mass(Material.WOOD, 100) == 1
    assert estimate_mass(Material.STONE, 100) == 2.5
    assert estimate_mass(Material.ICE, 100) == 0.6


def test_mass_scales_with_area():
    assert estimate_mass(Material.WOOD, 200) == 2


def test_elastic_equal_mass_collision():
    result = solve_impact(1, 1, 100, 1)

    assert result.projectile_velocity == pytest.approx(0)
    assert result.target_velocity == pytest.approx(100)
    assert result.dissipated_energy == pytest.approx(0)


def test_inelastic_equal_mass_collision():
    result = solve_impact(1, 1, 100, 0)

    assert result.projectile_velocity == pytest.approx(50)
    assert result.target_velocity == pytest.approx(50)
    assert result.dissipated_energy == pytest.approx(2500)


@pytest.mark.parametrize("restitution", [0, 0.25, 0.5, 1])
def test_conservation_laws(restitution):
    m1 = 2
    m2 = 3
    speed = 400

    result = solve_impact(
        m1,
        m2,
        speed,
        restitution,
    )

    final_momentum = m1 * result.projectile_velocity + m2 * result.target_velocity

    final_energy = (
        0.5 * m1 * result.projectile_velocity**2
        + result.transferred_energy
        + result.dissipated_energy
    )

    assert final_momentum == pytest.approx(result.incoming_momentum)

    assert final_energy == pytest.approx(result.incoming_energy)


def test_zero_speed():
    result = solve_impact(1, 2, 0, 0.5)

    assert result.impulse == 0
    assert result.dissipated_energy == 0
    assert result.transferred_energy == 0


def test_weak_impact():
    result = predict_damage(
        Material.WOOD,
        100,
        1,
        10,
    )

    assert not result.destroyed
    assert result.damage_ratio < 1


def test_strong_impact():
    result = predict_damage(
        Material.WOOD,
        100,
        1,
        1000,
    )

    assert result.destroyed


def test_ice_more_fragile_than_stone():
    ice = predict_damage(
        Material.ICE,
        100,
        1,
        400,
    )

    stone = predict_damage(
        Material.STONE,
        100,
        1,
        400,
    )

    assert ice.damage_ratio > stone.damage_ratio


def test_terrain_indestructible():
    result = predict_damage(
        Material.TERRAIN,
        100,
        1,
        10000,
    )

    assert not result.destroyed
    assert result.damage_ratio == 0


def test_tnt_detonation():
    result = predict_damage(
        Material.TNT,
        100,
        1,
        1000,
    )

    assert result.destroyed
    assert result.detonated


@pytest.mark.parametrize(
    "args",
    [
        (0, 1, 100, 0.5),
        (1, -1, 100, 0.5),
        (1, 1, -100, 0.5),
        (1, 1, 100, -0.1),
        (1, 1, 100, 1.1),
        (1, 1, float("nan"), 0.5),
    ],
)
def test_invalid_impact(args):
    with pytest.raises(ValueError):
        solve_impact(*args)
