from yeet.physics.contact import Contact
from yeet.physics.manifold import (
    ContactManifold,
    manifold_from_contact,
)
from yeet.physics.rigid_body import BodyShape
from yeet.physics.rigid_geometry import (
    body_axes,
    body_bounds,
    project_vertices,
    rectangle_vertices,
    to_local,
    to_world,
)
from yeet.physics.vector import Vec2

EPSILON = 1e-8


def circle_contact(first, second):
    if first.shape is not BodyShape.CIRCLE or second.shape is not BodyShape.CIRCLE:
        raise ValueError("Expected two circular bodies")

    delta = second.position - first.position

    distance = delta.length

    combined = first.radius + second.radius

    if distance > combined:
        return None

    normal = Vec2(1, 0) if distance <= EPSILON else delta / distance

    penetration = combined - distance

    point = first.position + normal * (first.radius - penetration / 2)

    return Contact(
        first=first,
        second=second,
        point=point,
        normal=normal,
        penetration=penetration,
    )


def circle_rectangle_contact(circle, rectangle):
    if circle.shape is not BodyShape.CIRCLE:
        raise ValueError("Expected circular body")

    if rectangle.shape is not BodyShape.RECTANGLE:
        raise ValueError("Expected rectangular body")

    local = to_local(
        rectangle,
        circle.position,
    )

    hw = rectangle.width / 2
    hh = rectangle.height / 2

    nearest = Vec2(
        max(-hw, min(hw, local.x)),
        max(-hh, min(hh, local.y)),
    )

    delta = nearest - local
    distance = delta.length

    horizontal, vertical = body_axes(rectangle)

    if distance > EPSILON:
        if distance > circle.radius:
            return None

        local_normal = delta / distance

        penetration = circle.radius - distance

    else:
        dx = hw - abs(local.x)
        dy = hh - abs(local.y)

        if dx <= dy:
            direction = 1.0 if local.x >= 0 else -1.0

            nearest = Vec2(
                direction * hw,
                local.y,
            )

            local_normal = Vec2(
                -direction,
                0,
            )

            penetration = circle.radius + dx

        else:
            direction = 1.0 if local.y >= 0 else -1.0

            nearest = Vec2(
                local.x,
                direction * hh,
            )

            local_normal = Vec2(
                0,
                -direction,
            )

            penetration = circle.radius + dy

    normal = horizontal * local_normal.x + vertical * local_normal.y

    return Contact(
        first=circle,
        second=rectangle,
        point=to_world(rectangle, nearest),
        normal=normal,
        penetration=max(0.0, penetration),
    )


def clip_polygon(vertices, edge_start, edge_end):
    if not vertices:
        return ()

    edge = edge_end - edge_start

    def signed_distance(point):
        return edge.cross(point - edge_start)

    output = []

    previous = vertices[-1]

    previous_distance = signed_distance(previous)

    for current in vertices:
        current_distance = signed_distance(current)

        previous_inside = previous_distance >= -EPSILON

        current_inside = current_distance >= -EPSILON

        if previous_inside != current_inside:
            denominator = previous_distance - current_distance

            if abs(denominator) > EPSILON:
                amount = previous_distance / denominator

                intersection = previous + (current - previous) * amount

                output.append(intersection)

        if current_inside:
            output.append(current)

        previous = current

        previous_distance = current_distance

    return tuple(output)


def intersection_polygon(first, second):
    vertices = rectangle_vertices(first)

    clipping = rectangle_vertices(second)

    for index, start in enumerate(clipping):
        end = clipping[(index + 1) % len(clipping)]

        vertices = clip_polygon(
            vertices,
            start,
            end,
        )

        if not vertices:
            break

    return vertices


def unique_points(points):
    accepted = []

    for point in points:
        if any((point - previous).length <= EPSILON for previous in accepted):
            continue

        accepted.append(point)

    return tuple(accepted)


def rectangle_contact_points(
    first,
    second,
    normal,
):
    points = unique_points(
        intersection_polygon(
            first,
            second,
        )
    )

    first_vertices = rectangle_vertices(first)
    second_vertices = rectangle_vertices(second)

    first_face = max(point.dot(normal) for point in first_vertices)

    second_face = min(point.dot(normal) for point in second_vertices)

    plane = (first_face + second_face) / 2

    if not points:
        first_support = max(
            first_vertices,
            key=lambda point: point.dot(normal),
        )

        second_support = min(
            second_vertices,
            key=lambda point: point.dot(normal),
        )

        return ((first_support + second_support) / 2,)

    tangent = normal.perpendicular()

    minimum = min(point.dot(tangent) for point in points)

    maximum = max(point.dot(tangent) for point in points)

    first_point = normal * plane + tangent * minimum

    if maximum - minimum <= EPSILON:
        return (first_point,)

    second_point = normal * plane + tangent * maximum

    return (
        first_point,
        second_point,
    )


def rectangle_manifold(first, second):
    if (
        first.shape is not BodyShape.RECTANGLE
        or second.shape is not BodyShape.RECTANGLE
    ):
        raise ValueError("Expected rectangular bodies")

    first_vertices = rectangle_vertices(first)
    second_vertices = rectangle_vertices(second)

    axes = (
        *body_axes(first),
        *body_axes(second),
    )

    normal = None
    penetration = float("inf")

    for axis in axes:
        a = project_vertices(
            first_vertices,
            axis,
        )

        b = project_vertices(
            second_vertices,
            axis,
        )

        positive = a.maximum - b.minimum
        negative = b.maximum - a.minimum

        if positive < -EPSILON or negative < -EPSILON:
            return None

        overlap = min(
            positive,
            negative,
        )

        if overlap < penetration:
            penetration = max(0.0, overlap)

            normal = axis if positive <= negative else -axis

    if normal is None:
        return None

    points = rectangle_contact_points(
        first,
        second,
        normal,
    )

    return ContactManifold(
        first=first,
        second=second,
        normal=normal,
        penetration=penetration,
        points=points,
    )


def collide_bodies(first, second):
    if first is second:
        return None

    if first.static and second.static:
        return None

    if not body_bounds(first).overlaps(body_bounds(second)):
        return None

    if first.shape is BodyShape.CIRCLE:
        if second.shape is BodyShape.CIRCLE:
            contact = circle_contact(
                first,
                second,
            )
        else:
            contact = circle_rectangle_contact(
                first,
                second,
            )

        return manifold_from_contact(contact) if contact is not None else None

    if second.shape is BodyShape.CIRCLE:
        contact = circle_rectangle_contact(
            second,
            first,
        )

        return manifold_from_contact(contact).flipped() if contact is not None else None

    return rectangle_manifold(
        first,
        second,
    )
