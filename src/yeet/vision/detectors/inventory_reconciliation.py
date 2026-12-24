from collections import Counter

from yeet.vision.detectors.species_router import BIRD_KINDS


def reconcile_inventory(
    entities,
    expected_birds,
    expected_pigs,
    *,
    identity_verified=False,
    initial_frame=False,
):
    active = identity_verified and initial_frame

    accepted = []
    quarantined = []

    if active:
        for kind, count in expected_birds.items():
            if kind not in BIRD_KINDS:
                raise ValueError(f"Unknown species: {kind}")

            if type(count) is not int or count < 0:
                raise ValueError(f"Invalid count: {kind}")

        if type(expected_pigs) is not int or expected_pigs < 0:
            raise ValueError("Invalid pig count")

    for entity in entities:
        kind = entity["kind"]

        if active and kind in BIRD_KINDS and expected_birds.get(kind, 0) == 0:
            quarantined.append(
                {
                    **entity,
                    "reason": "unexpected_inventory_species",
                }
            )
        else:
            accepted.append(dict(entity))

    observed_birds = Counter(
        entity["kind"] for entity in accepted if entity["kind"] in BIRD_KINDS
    )

    observed_pigs = sum(entity["kind"] == "pig" for entity in accepted)

    missing = {}
    surplus = {}
    missing_pigs = None
    surplus_pigs = None
    consistent = None

    if active:
        expected = Counter(expected_birds)

        missing = dict(expected - observed_birds)
        surplus = dict(observed_birds - expected)

        missing_pigs = max(0, expected_pigs - observed_pigs)

        surplus_pigs = max(0, observed_pigs - expected_pigs)

        consistent = not (missing or surplus or missing_pigs or surplus_pigs)

    return {
        "entities": accepted,
        "quarantined": quarantined,
        "metadata_active": active,
        "observed_birds": dict(observed_birds),
        "observed_pigs": observed_pigs,
        "missing_birds": missing,
        "surplus_birds": surplus,
        "missing_pigs": missing_pigs,
        "surplus_pigs": surplus_pigs,
        "inventory_consistent": consistent,
    }
