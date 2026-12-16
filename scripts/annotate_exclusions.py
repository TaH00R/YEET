import argparse
import json
from pathlib import Path

import cv2
import numpy as np

KINDS = {
    ord("1"): "terrain",
    ord("2"): "slingshot",
    ord("3"): "bird",
    ord("4"): "pig",
    ord("5"): "background",
    ord("6"): "hud",
}

COLORS = {
    "terrain": (0, 0, 255),
    "slingshot": (255, 0, 255),
    "bird": (0, 255, 255),
    "pig": (0, 255, 0),
    "background": (255, 150, 0),
    "hud": (180, 180, 180),
}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--seams",
        type=Path,
        default=Path("data/evaluation/seams"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/calibration/exclusions.json"),
    )

    args = parser.parse_args()

    paths = sorted(args.directory.glob("level_*.png"))

    if not paths:
        raise SystemExit("No screenshots found")

    annotations = {}

    if args.output.exists():
        annotations = json.loads(args.output.read_text())

    index = 0
    kind = "terrain"
    points = []
    show_proposals = True
    window = "YEET Exclusion Annotation"

    def save():
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        args.output.write_text(json.dumps(annotations, indent=2))

    def render():
        path = paths[index]

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read {path}")

        overlay = image.copy()

        for polygon in annotations.get(path.stem, []):
            vertices = np.asarray(
                polygon["points"],
                dtype=np.int32,
            )

            cv2.fillPoly(
                overlay,
                [vertices],
                COLORS[polygon["kind"]],
            )

        display = cv2.addWeighted(
            image,
            0.65,
            overlay,
            0.35,
            0,
        )

        if show_proposals:
            report = args.seams / path.stem / "report.json"

            if report.exists():
                data = json.loads(report.read_text())

                for stats in data["materials"].values():
                    for region in stats["regions"]:
                        x = region["x"]
                        y = region["y"]
                        width = region["width"]
                        height = region["height"]

                        cv2.rectangle(
                            display,
                            (x, y),
                            (
                                x + width - 1,
                                y + height - 1,
                            ),
                            (255, 255, 255),
                            1,
                        )

        if points:
            vertices = np.asarray(
                points,
                dtype=np.int32,
            )

            if len(points) >= 2:
                cv2.polylines(
                    display,
                    [vertices],
                    False,
                    COLORS[kind],
                    2,
                )

            for point in points:
                cv2.circle(
                    display,
                    point,
                    4,
                    COLORS[kind],
                    -1,
                )

        count = len(annotations.get(path.stem, []))

        label = (
            f"{path.stem} | {kind.upper()} | "
            f"Polygons: {count} | Vertices: {len(points)}"
        )

        cv2.rectangle(
            display,
            (0, 0),
            (900, 45),
            (0, 0, 0),
            -1,
        )

        cv2.putText(
            display,
            label,
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        cv2.imshow(window, display)

    def commit():
        if len(points) < 3:
            return

        annotations.setdefault(
            paths[index].stem,
            [],
        ).append(
            {
                "kind": kind,
                "points": points.copy(),
            }
        )

        points.clear()
        save()
        render()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            render()

        elif event == cv2.EVENT_RBUTTONDOWN:
            commit()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    cv2.setMouseCallback(window, on_mouse)

    render()

    while True:
        key = cv2.waitKey(0) & 0xFF

        if key in KINDS:
            points.clear()
            kind = KINDS[key]

        elif key == ord("n"):
            points.clear()
            index = (index + 1) % len(paths)

        elif key == ord("p"):
            points.clear()
            index = (index - 1) % len(paths)

        elif key == ord("u"):
            if points:
                points.pop()
            else:
                polygons = annotations.get(
                    paths[index].stem,
                    [],
                )

                if polygons:
                    polygons.pop()
                    save()

        elif key == ord("c"):
            points.clear()

        elif key == ord("v"):
            show_proposals = not show_proposals

        elif key == 13:
            commit()

        elif key in (ord("q"), 27):
            break

        render()

    save()
    cv2.destroyAllWindows()

    print("\n========== ANNOTATIONS ==========")

    for path in paths:
        polygons = annotations.get(path.stem, [])

        print(f"{path.stem}: {len(polygons)} polygons")

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
