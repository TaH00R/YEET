import argparse
import json
from math import cos, radians, sin
from pathlib import Path
from time import perf_counter_ns

import cv2
from shoot_at import load_models

from yeet.physics.support_graph import build_support_graph
from yeet.planning.planner import plan_level
from yeet.vision.block_pipeline import BlockPipeline
from yeet.world.entities import EntityObservation, Pig
from yeet.world.geometry import BoundingBox, Point, SlingshotCoordinates


def screen_point(coordinates, position):
    point = coordinates.to_screen(position)

    return round(point.x), round(point.y)


def save_preview(
    image,
    blocks,
    pigs,
    coordinates,
    shot,
    launch_model,
    position_model,
    gravity,
    output,
):
    frame = image.copy()

    for block in blocks:
        x, y, width, height = block.bbox.as_tuple()

        cv2.rectangle(
            frame,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 165, 255),
            1,
        )

    for pig in pigs:
        x, y, width, height = pig.bbox.as_tuple()

        cv2.rectangle(
            frame,
            (x, y),
            (x + width - 1, y + height - 1),
            (0, 255, 0),
            2,
        )

    anchor = coordinates.origin

    cv2.circle(
        frame,
        (round(anchor.x), round(anchor.y)),
        6,
        (255, 255, 255),
        2,
    )

    if shot is not None:
        target = next(
            (entity for entity in (*blocks, *pigs) if entity.id == shot.target_id),
            None,
        )

        if target is not None:
            center = target.center

            cv2.circle(
                frame,
                (round(center.x), round(center.y)),
                12,
                (0, 0, 255),
                2,
            )

        angle = radians(shot.pullback_angle)

        pullback = Point(
            shot.pullback_distance * cos(angle),
            shot.pullback_distance * sin(angle),
        )

        release = coordinates.to_screen(Point(-pullback.x, -pullback.y))

        cv2.line(
            frame,
            (round(anchor.x), round(anchor.y)),
            (round(release.x), round(release.y)),
            (255, 0, 255),
            2,
        )

        origin = position_model.predict(pullback)

        velocity = launch_model.predict(pullback)

        previous = None

        for index in range(201):
            time = shot.flight_time * index / 200

            position = Point(
                origin.x + velocity.x * time,
                origin.y + velocity.y * time - 0.5 * gravity * time**2,
            )

            current = screen_point(
                coordinates,
                position,
            )

            if previous is not None:
                cv2.line(
                    frame,
                    previous,
                    current,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            previous = current

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(output), frame):
        raise RuntimeError("Cannot save preview")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--anchor",
        nargs=2,
        type=float,
        required=True,
    )

    parser.add_argument(
        "--pig",
        nargs=4,
        type=int,
        action="append",
        required=True,
    )

    parser.add_argument(
        "--ground-y",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("data/calibration"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/planning"),
    )

    parser.add_argument(
        "--radius",
        type=float,
        default=12.0,
    )

    parser.add_argument(
        "--structure-roi",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=None,
    )

    args = parser.parse_args()

    image = cv2.imread(str(args.image))

    if image is None:
        raise RuntimeError(f"Cannot read {args.image}")

    anchor = Point(*args.anchor)

    coordinates = SlingshotCoordinates(
        origin=anchor,
        scale=1.0,
    )

    (
        gravity,
        launch_model,
        position_model,
        position_rmse,
        domain,
    ) = load_models(args.calibration)

    pigs = []

    for identifier, values in enumerate(
        args.pig,
        start=1,
    ):
        bbox = BoundingBox(*values)

        pigs.append(
            Pig(
                EntityObservation(
                    identifier,
                    bbox.center,
                    bbox,
                    1.0,
                )
            )
        )

    pipeline = BlockPipeline()
    pipeline.warmup()

    start = perf_counter_ns()

    detection = pipeline.detect(
        image,
        exclusions=tuple(pig.bbox for pig in pigs),
        start_id=len(pigs) + 1,
    )

    perception_ms = (perf_counter_ns() - start) / 1e6

    margin = image.shape[1] * 0.15

    left = min(pig.bbox.x for pig in pigs) - margin
    right = max(pig.bbox.right for pig in pigs) + margin

    blocks = tuple(
        block
        for block in detection.blocks
        if (
            block.score >= 0.70
            and block.center.x > anchor.x
            and block.bbox.right >= left
            and block.bbox.x <= right
        )
    )

    if args.structure_roi is not None:
        x0, y0, x1, y1 = args.structure_roi
        height, width = image.shape[:2]

        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            parser.error("Invalid structure ROI")

        previous_count = len(blocks)

        blocks = tuple(
            block
            for block in blocks
            if (x0 <= block.center.x < x1 and y0 <= block.center.y < y1)
        )

        print(f"ROI excluded: {previous_count - len(blocks)}")

    graph = build_support_graph(
        blocks,
        tuple(pigs),
        ground_y=args.ground_y,
    )

    start = perf_counter_ns()

    result = plan_level(
        graph=graph,
        coordinates=coordinates,
        launch_model=launch_model,
        position_model=position_model,
        gravity=gravity,
        ground_y=args.ground_y,
        projectile_mass=10.0,
        radius=args.radius,
        domain=domain,
    )

    planning_ms = (perf_counter_ns() - start) / 1e6

    print("========== PERCEPTION ==========")
    print(f"Detected blocks: {len(detection.blocks)}")
    print(f"Considered blocks: {len(blocks)}")
    print(f"Pigs: {len(pigs)}")
    print(f"Perception: {perception_ms:.3f} ms")

    print("\n========== CALIBRATION ==========")
    print(f"Gravity: {gravity:.6f}")
    print(f"Position RMSE: {position_rmse:.3f} px")

    print("\n========== PLANNING ==========")
    print(f"Searched targets: {result.searched_targets}")
    print(f"Reachable targets: {result.reachable_targets}")
    print(f"Trajectories: {result.evaluated_trajectories}")
    print(f"Blocked: {result.blocked_trajectories}")
    print(f"Candidates: {result.generated_candidates}")
    print(f"Planning: {planning_ms:.3f} ms")
    print(f"Productive: {result.productive}")

    best = result.best

    report = {
        "image": str(args.image),
        "anchor": args.anchor,
        "ground_y": args.ground_y,
        "detected_blocks": len(detection.blocks),
        "considered_blocks": len(blocks),
        "pig_count": len(pigs),
        "perception_ms": perception_ms,
        "planning_ms": planning_ms,
        "productive": result.productive,
        "shot": None,
    }

    if best is not None:
        shot = best.candidate

        print("\n========== SELECTED SHOT ==========")
        print(f"Target: {shot.target_id}")
        print(f"Distance: {shot.pullback_distance:.6f}")
        print(f"Angle: {shot.pullback_angle:.6f}")
        print(f"Impact speed: {shot.impact_speed:.3f}")
        print(f"Flight time: {shot.flight_time:.3f}")
        print(f"Pigs eliminated: {best.eliminated_pigs}")
        print(f"Blocks destroyed: {best.destroyed_blocks}")
        print(f"Reward: {best.reward:.3f}")
        print(f"Utility: {best.utility:.3f}")

        report["shot"] = {
            "target_id": shot.target_id,
            "distance": shot.pullback_distance,
            "angle": shot.pullback_angle,
            "flight_time": shot.flight_time,
            "impact_speed": shot.impact_speed,
            "reward": best.reward,
            "utility": best.utility,
        }

    args.output.mkdir(
        parents=True,
        exist_ok=True,
    )

    (args.output / "plan.json").write_text(json.dumps(report, indent=2))

    save_preview(
        image,
        blocks,
        pigs,
        coordinates,
        best.candidate if best is not None else None,
        launch_model,
        position_model,
        gravity,
        args.output / "preview.png",
    )

    print(f"\nResults: {args.output}")
    print("DRY RUN: No bird launched")


if __name__ == "__main__":
    main()
