from yeet.control.spatial_inventory import (
    InventoryFrame,
    resolve_spatial_inventory,
)
from yeet.world.geometry import BoundingBox

LOADED = BoundingBox(465, 658, 15, 15)
QUEUED = BoundingBox(390, 710, 36, 42)


def frame(blocks=62, species="red", loaded=LOADED):
    return InventoryFrame(
        queue=(QUEUED,),
        loaded_box=loaded,
        loaded_species=species,
        blocks=blocks,
    )


def test_fluctuating_block_count():
    frames = tuple(frame(count) for count in (62, 61, 62, 63, 62, 61, 62, 62, 62))

    strict = resolve_spatial_inventory(frames)

    independent = resolve_spatial_inventory(
        frames,
        require_block_consensus=False,
    )

    assert not strict.stable
    assert independent.stable
    assert independent.observation.birds == 2
    assert independent.observation.blocks == 62
    assert independent.confidence == 1.0


def test_species_disagreement_still_rejected():
    frames = (
        frame(species="red"),
        frame(species="blues"),
    ) * 4

    assert not resolve_spatial_inventory(
        frames,
        require_block_consensus=False,
    ).stable


def test_loaded_geometry_still_verified():
    frames = (
        frame(),
        frame(loaded=BoundingBox(650, 500, 15, 15)),
    ) * 4

    assert not resolve_spatial_inventory(
        frames,
        require_block_consensus=False,
    ).stable


def test_actual_block_count_preserved():
    result = resolve_spatial_inventory(
        (frame(blocks=62),) * 4,
        require_block_consensus=False,
    )

    assert result.stable
    assert result.observation.blocks == 62


def test_insufficient_observations():
    assert not resolve_spatial_inventory(
        (frame(),) * 2,
        require_block_consensus=False,
    ).stable
