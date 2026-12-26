from yeet.vision.detectors.entity_verification import pig_skin_fraction
from yeet.world.geometry import BoundingBox

BIRD_KINDS = frozenset(
    {
        "red",
        "yellow",
        "blue",
        "black",
        "white",
        "green",
        "terence",
        "orange",
        "pink",
    }
)


def recover_damaged_pigs(
    image,
    learned,
    routed,
    minimum_score=0.30,
    minimum_skin=0.20,
):
    pigs = [entity for entity in routed if entity["kind"] == "pig"]

    if not pigs:
        return list(routed)

    smallest = min(min(pig["bbox"][2:]) for pig in pigs)
    recovered = []

    for entity in sorted(learned, key=lambda item: -item["score"]):
        if entity["kind"] != "pig" or entity["score"] < minimum_score:
            continue

        x, y, width, height = (round(value) for value in entity["bbox"])

        if min(width, height) < smallest * 0.70:
            continue

        box = BoundingBox(x, y, width, height)

        if any(
            box.intersection_area(BoundingBox(*(round(v) for v in pig["bbox"]))) > 0
            for pig in (*pigs, *recovered)
        ):
            continue

        if pig_skin_fraction(image, (x, y, width, height)) < minimum_skin:
            continue

        recovered.append({**entity, "perception_source": "learned"})

    return [*routed, *recovered]


def terrain_coverage(bbox, terrain):
    x, y, width, height = (round(value) for value in bbox)
    region = terrain[max(0, y) : max(0, y + height), max(0, x) : max(0, x + width)]

    return float((region > 0).mean()) if region.size else 0.0


def buried_entities(entities, terrain, maximum_coverage=0.50):
    if terrain is None:
        return []

    return [
        entity
        for entity in entities
        if terrain_coverage(entity["bbox"], terrain) > maximum_coverage
    ]


def route_species(learned, hybrid):
    birds = [
        {
            **entity,
            "perception_source": "learned",
        }
        for entity in learned
        if entity["kind"] in BIRD_KINDS
    ]

    pigs = [
        {
            **entity,
            "perception_source": "hybrid",
        }
        for entity in hybrid
        if entity["kind"] == "pig"
    ]

    return birds + pigs
