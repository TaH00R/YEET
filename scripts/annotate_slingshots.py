import argparse
import json
from pathlib import Path

import cv2


def annotate(path):
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Failed to load {path}")

    height, width = image.shape[:2]

    scale = min(1.0, 1280 / width, 800 / height)

    preview = cv2.resize(
        image,
        (
            round(width * scale),
            round(height * scale),
        ),
    )

    points = []

    window = "YEET annotation"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.clear()
            points.append(
                (
                    x * width / preview.shape[1],
                    y * height / preview.shape[0],
                )
            )

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        canvas = preview.copy()

        if points:
            x, y = points[0]

            cv2.drawMarker(
                canvas,
                (
                    round(x * preview.shape[1] / width),
                    round(y * preview.shape[0] / height),
                ),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                20,
                2,
            )

        cv2.putText(
            canvas,
            f"{path.name} | Click anchor | Enter: save",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

        cv2.imshow(window, canvas)

        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            cv2.destroyAllWindows()
            return None

        if key == ord("r"):
            points.clear()

        if key in (10, 13) and points:
            break

    cv2.destroyAllWindows()

    x, y = points[0]

    return {
        "image": path.name,
        "width": width,
        "height": height,
        "anchor": [
            round(x, 2),
            round(y, 2),
        ],
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/evaluation/normalized"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/evaluation/annotations/slingshots.json"),
    )

    args = parser.parse_args()

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = {}

    if args.output.exists():
        records = {item["image"]: item for item in json.loads(args.output.read_text())}

    paths = sorted(args.input.glob("*.png"))

    for path in paths:
        if path.name in records:
            continue

        result = annotate(path)

        if result is None:
            break

        records[path.name] = result

        args.output.write_text(
            json.dumps(
                list(records.values()),
                indent=2,
            ),
            encoding="utf-8",
        )

        print(result)

    print(f"Annotated: {len(records)}/{len(paths)}")


if __name__ == "__main__":
    main()
