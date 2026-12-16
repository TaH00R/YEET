from yeet.physics.rigid_geometry import body_bounds


def brute_force_pairs(bodies):
    bodies = tuple(bodies)

    bounds = tuple(body_bounds(body) for body in bodies)

    pairs = []

    for i, first in enumerate(bodies):
        for j in range(i + 1, len(bodies)):
            second = bodies[j]

            if first.static and second.static:
                continue

            if bounds[i].overlaps(bounds[j]):
                pairs.append((first, second))

    return tuple(pairs)


def sweep_and_prune(bodies):
    entries = [(body, body_bounds(body)) for body in bodies]

    entries.sort(
        key=lambda item: (
            item[1].minimum.x,
            item[0].identifier,
        )
    )

    active = []
    pairs = []

    for body, bounds in entries:
        active = [
            (previous, previous_bounds)
            for previous, previous_bounds in active
            if previous_bounds.maximum.x >= bounds.minimum.x
        ]

        for previous, previous_bounds in active:
            if previous.static and body.static:
                continue

            if not previous_bounds.overlaps(bounds):
                continue

            if previous.identifier < body.identifier:
                pairs.append((previous, body))
            else:
                pairs.append((body, previous))

        active.append((body, bounds))

    pairs.sort(
        key=lambda pair: (
            pair[0].identifier,
            pair[1].identifier,
        )
    )

    return tuple(pairs)
