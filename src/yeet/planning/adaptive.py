from yeet.physics.collision import CollisionScene
from yeet.physics.collision_coordinates import to_collision_box
from yeet.physics.support_graph import build_support_graph
from yeet.planning.evaluation import evaluate_shot
from yeet.planning.experience import best_experiences
from yeet.planning.exploration import (
    already_attempted,
    inside_domain,
    parameter_distance,
    propose_parameters,
)
from yeet.planning.trajectory_adapter import launch_candidate
from yeet.planning.trajectory_identity import TrajectoryMemory


class AdaptiveShotContext:
    def __init__(self, state, result, planner):
        self.state = state
        self.result = result
        self.planner = planner

        self.graph = build_support_graph(
            result.considered_blocks,
            state.pigs,
            ground_y=result.ground_y,
        )

        boxes = tuple(
            to_collision_box(
                str(identifier),
                entity.bbox,
                result.coordinates,
            )
            for identifier, entity in sorted(self.graph.entities.items())
        )

        self.scene = CollisionScene(
            (*boxes, *result.terrain),
            result.radius,
        )

    def evaluate(self, parameters, candidate_id):
        distance, angle = parameters

        if not inside_domain(
            distance,
            angle,
            self.planner.domain,
        ):
            return None

        candidate = launch_candidate(
            candidate_id,
            distance,
            angle,
            self.planner.launch_model,
            self.planner.position_model,
            self.planner.gravity,
            self.scene,
            self.state.slingshot.anchor.y - self.result.ground_y,
            self.result.projectile_mass,
            self.result.breach,
        )

        if candidate is None or candidate.target_id in self.graph.indestructible:
            return None

        return evaluate_shot(
            self.graph,
            candidate,
            self.result.ground_y,
            self.planner.gravity,
        )


def evaluate_parameters(
    state,
    result,
    planner,
    parameters,
    candidate_id,
):
    return AdaptiveShotContext(
        state,
        result,
        planner,
    ).evaluate(
        parameters,
        candidate_id,
    )


def shot_parameters(evaluation):
    return (
        evaluation.candidate.pullback_distance,
        evaluation.candidate.pullback_angle,
    )


def exhausted_shots(experiences, saturation=None, patience=2, radius=1.0):
    def effective(item):
        distance = item.distance

        return (
            distance if saturation is None else min(distance, saturation),
            item.angle,
        )

    won = [effective(item) for item in experiences if item.stars > 0]

    return tuple(
        center
        for center in won
        if sum(parameter_distance(center, other) <= radius for other in won) >= patience
    )


def select_adaptive(
    evaluations,
    experiences,
    excluded,
    saturation=None,
):
    available = [
        evaluation
        for evaluation in evaluations
        if not already_attempted(
            *shot_parameters(evaluation),
            excluded,
        )
    ]

    if not available:
        return None

    if not experiences:
        return max(
            available,
            key=lambda item: item.utility,
        )

    exhausted = exhausted_shots(experiences, saturation)

    def near_exhausted(distance, angle):
        if saturation is not None:
            distance = min(distance, saturation)

        return any(
            parameter_distance((distance, angle), center) <= 1.0 for center in exhausted
        )

    unexplored = [
        evaluation
        for evaluation in available
        if not near_exhausted(*shot_parameters(evaluation))
    ]

    if unexplored:
        available = unexplored

    centers = tuple(
        item
        for item in best_experiences(experiences)
        if item.stars > 0 and not near_exhausted(item.distance, item.angle)
    )

    def novelty(evaluation):
        parameters = shot_parameters(evaluation)

        return min(
            (parameter_distance(parameters, old) for old in excluded),
            default=5.0,
        )

    def exploitation(evaluation):
        parameters = shot_parameters(evaluation)

        return max(
            (
                item.stars * 10000
                + (item.score or 0) / 10
                - 100 * (item.shots - 1)
                - 300
                * parameter_distance(
                    parameters,
                    (item.distance, item.angle),
                )
                for item in centers
            ),
            default=0.0,
        )

    if not centers:
        return max(
            available,
            key=lambda item: item.utility + 40 * min(novelty(item), 3.0),
        )

    if len(experiences) % 4 == 3:
        return max(
            available,
            key=lambda item: (
                min(novelty(item), 4.0),
                item.utility,
            ),
        )

    return max(
        available,
        key=lambda item: (
            exploitation(item) + 40 * min(novelty(item), 3.0) + 0.02 * item.utility
        ),
    )


def adaptive_plan(
    state,
    result,
    planner,
    experiences,
    excluded,
):
    original = result.planning.ranking.evaluations

    if not experiences:
        return select_adaptive(
            original,
            experiences,
            excluded,
        )

    history = TrajectoryMemory(
        planner.launch_model,
        planner.position_model,
        excluded,
    )

    pool = TrajectoryMemory(
        planner.launch_model,
        planner.position_model,
    )

    evaluations = []
    rejected_equivalent = 0

    def add(evaluation):
        nonlocal rejected_equivalent

        if evaluation.reward <= 0:
            return

        parameters = shot_parameters(evaluation)

        if already_attempted(*parameters, excluded):
            return

        if history.contains(*parameters):
            rejected_equivalent += 1
            return

        if pool.contains(*parameters):
            rejected_equivalent += 1
            return

        pool.add(*parameters)
        evaluations.append(evaluation)

    for evaluation in original:
        add(evaluation)

    proposals = propose_parameters(
        experiences,
        excluded,
        planner.domain,
    )

    proposals = list(proposals)

    saturation = planner.launch_model.saturation_distance

    if saturation is not None:
        for offset in (
            -10.0,
            -5.0,
            -3.0,
            -2.0,
            -1.0,
            0.0,
            1.0,
        ):
            distance = saturation + offset

            for experience in best_experiences(experiences):
                for angle_offset in (
                    -3.0,
                    -2.0,
                    -1.0,
                    -0.5,
                    0.0,
                    0.5,
                    1.0,
                    2.0,
                    3.0,
                ):
                    angle = experience.angle + angle_offset

                    if inside_domain(
                        distance,
                        angle,
                        planner.domain,
                    ):
                        proposals.append((distance, angle))

    proposals = tuple(dict.fromkeys(proposals))

    context = AdaptiveShotContext(
        state,
        result,
        planner,
    )

    next_id = (
        max(
            (item.candidate.candidate_id for item in original),
            default=-1,
        )
        + 1
    )

    for parameters in proposals:
        if already_attempted(*parameters, excluded):
            continue

        if history.contains(*parameters):
            rejected_equivalent += 1
            continue

        if pool.contains(*parameters):
            rejected_equivalent += 1
            continue

        evaluation = context.evaluate(
            parameters,
            next_id,
        )

        if evaluation is None:
            continue

        add(evaluation)

        next_id += 1

    print(f"Adaptive proposals: {len(proposals)}")
    print(f"Unique strategy pool: {len(evaluations)}")
    print(f"Equivalent trajectories rejected: {rejected_equivalent}")
    print(f"Previous experiences: {len(experiences)}")

    return select_adaptive(
        evaluations,
        experiences,
        excluded,
        saturation,
    )
