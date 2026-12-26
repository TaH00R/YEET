from statistics import median

import numpy as np

SHIFTS = (0, 1, 2, 4)
OVERLAP = 0.30
CONTAINMENT = 0.40
SPECIES_MARGIN = 1.20


def shift_up(image, pixels):
    if pixels == 0:
        return image

    return np.concatenate(
        (image[pixels:], np.repeat(image[-1:], pixels, axis=0)),
    )


def intersection_area(first, second):
    ax, ay, aw, ah = first
    bx, by, bw, bh = second

    width = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0.0, min(ay + ah, by + bh) - max(ay, by))

    return width * height


def bbox_overlap(first, second):
    intersection = intersection_area(first, second)
    union = first[2] * first[3] + second[2] * second[3] - intersection

    return intersection / union if union > 0 else 0.0


def competes(stronger, weaker):
    area = weaker[2] * weaker[3]

    return (
        bbox_overlap(stronger, weaker) >= OVERLAP
        or intersection_area(stronger, weaker) >= CONTAINMENT * area
    )


def group_detections(views):
    groups = []

    for index, entities in enumerate(views):
        for entity in sorted(entities, key=lambda item: -item["score"]):
            group = next(
                (
                    items
                    for items in groups
                    if items[0][1]["kind"] == entity["kind"]
                    and all(view != index for view, _ in items)
                    and bbox_overlap(items[0][1]["bbox"], entity["bbox"]) >= OVERLAP
                ),
                None,
            )

            if group is None:
                groups.append([(index, entity)])
            else:
                group.append((index, entity))

    return groups


def summarize(group):
    entities = [entity for _, entity in group]
    edges = [
        (x, y, x + width, y + height)
        for x, y, width, height in (item["bbox"] for item in entities)
    ]
    left, top, right, bottom = (median(values) for values in zip(*edges, strict=True))

    return {
        **entities[0],
        "bbox": [left, top, right - left, bottom - top],
        "score": max(item["score"] for item in entities),
    }


def merge_views(views, minimum_support=2):
    if minimum_support < 1 or minimum_support > len(views):
        raise ValueError("Invalid shift support")

    pigs = []
    birds = []

    for group in group_detections(views):
        entity = summarize(group)

        if entity["kind"] == "pig":
            pigs.append(entity)
        elif len(group) >= minimum_support:
            birds.append((sum(item["score"] for _, item in group), entity))

    birds.sort(key=lambda item: -item[0])

    accepted = [
        entity
        for index, (weight, entity) in enumerate(birds)
        if not any(
            other >= weight * SPECIES_MARGIN
            and competes(stronger["bbox"], entity["bbox"])
            for other, stronger in birds[:index]
        )
    ]

    return sorted([*pigs, *accepted], key=lambda item: -item["score"])


def predict_consensus(predict, image):
    views = []
    reference = None

    for pixels in SHIFTS:
        result = predict(shift_up(image, pixels))
        reference = result if reference is None else reference

        views.append(
            [
                {
                    **entity,
                    "bbox": [
                        entity["bbox"][0],
                        entity["bbox"][1] + pixels,
                        *entity["bbox"][2:],
                    ],
                }
                for entity in result["entities"]
            ]
        )

    return {**reference, "entities": merge_views(views)}
