import pytest

from yeet.physics.projectile_mass import (
    ProjectileMassConfig,
    estimate_projectile_mass,
)
from yeet.world.abilities import BirdSpecies


def test_reference_mass():
    assert estimate_projectile_mass(
        BirdSpecies.RED,
        14.0,
    ) == pytest.approx(10.0)


def test_small_projectile():
    assert estimate_projectile_mass(
        BirdSpecies.BLUES,
        7.0,
    ) == pytest.approx(2.5)


def test_large_projectile():
    assert estimate_projectile_mass(
        BirdSpecies.TERENCE,
        28.0,
    ) == pytest.approx(40.0)


def test_minimum_mass_bound():
    assert estimate_projectile_mass(
        BirdSpecies.RED,
        1.0,
    ) == pytest.approx(2.5)


def test_maximum_mass_bound():
    assert estimate_projectile_mass(
        BirdSpecies.TERENCE,
        100.0,
    ) == pytest.approx(40.0)


def test_species_density_override():
    config = ProjectileMassConfig(
        species_density=((BirdSpecies.TERENCE, 2.0),),
    )

    assert estimate_projectile_mass(
        BirdSpecies.TERENCE,
        14.0,
        config,
    ) == pytest.approx(20.0)


def test_unknown_species_fallback():
    assert estimate_projectile_mass(
        BirdSpecies.UNKNOWN,
        28.0,
    ) == pytest.approx(10.0)


def test_no_implicit_density_difference():
    red = estimate_projectile_mass(
        BirdSpecies.RED,
        14.0,
    )

    bomb = estimate_projectile_mass(
        BirdSpecies.BOMB,
        14.0,
    )

    assert red == bomb


def test_invalid_species():
    with pytest.raises(TypeError):
        estimate_projectile_mass(
            "invalid",
            14.0,
        )


def test_duplicate_species_calibration():
    with pytest.raises(ValueError):
        ProjectileMassConfig(
            species_density=(
                (BirdSpecies.RED, 1.0),
                (BirdSpecies.RED, 2.0),
            ),
        )


def test_invalid_species_density():
    with pytest.raises(ValueError):
        ProjectileMassConfig(
            species_density=((BirdSpecies.RED, -1.0),),
        )


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("reference_mass", 0.0),
        ("reference_radius", -1.0),
        ("minimum_ratio", 2.0),
        ("maximum_ratio", 0.5),
        ("reference_mass", float("nan")),
    ],
)
def test_invalid_mass_configuration(parameter, value):
    with pytest.raises(ValueError):
        ProjectileMassConfig(**{parameter: value})


@pytest.mark.parametrize(
    "radius",
    [
        0.0,
        -1.0,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_radius(radius):
    with pytest.raises(ValueError):
        estimate_projectile_mass(
            BirdSpecies.RED,
            radius,
        )
