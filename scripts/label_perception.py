import argparse
import json
from pathlib import Path

import cv2

SPECIES = {
    ord("1"): "red",
    ord("2"): "yellow",
    ord("3"): "blue",
    ord("4"): "black",
    ord("5"): "white",
    ord("6"): "green",
    ord("7"): "terence",
    ord("8"): "orange",
    ord("9"): "pink",
    ord("p"): "pig",
    ord("g"): "slingshot",
}

WINDOW = "YEET Perception Labeller"


def label_image(path: Path, destination: Path) -> bool:
    image = cv2.imread(str(path))

    if image is None:
        raise ValueError(f"Unable to read {path}")

    height, width = image.shape[:2]

    annotations = []
    selected = "red"
    loaded = False

    if destination.exists():
        data = json.loads(destination.read_text())

        if data["width"] != width or data["height"] != height:
            raise ValueError("Existing annotation dimensions differ")

        annotations = data["entities"]

    scale = min(1.0, 1400 / width, 800 / height)

    display_width = max(1, round(width * scale))
    display_height = max(1, round(height * scale))

    scale_x = display_width / width
    scale_y = display_height / height

    preview = cv2.resize(
        image,
        (display_width, display_height),
        interpolation=cv2.INTER_AREA,
    )

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    while True:
        canvas = preview.copy()

        for entity in annotations:
            x, y, w, h = entity["bbox"]

            x0 = round(x * scale_x)
            y0 = round(y * scale_y)
            x1 = round((x + w) * scale_x)
            y1 = round((y + h) * scale_y)

            color = (0, 255, 0) if entity["kind"] == "pig" else (0, 165, 255)

            label = entity["kind"]

            if entity.get("loaded", False):
                label += " [loaded]"

            cv2.rectangle(
                canvas,
                (x0, y0),
                (x1, y1),
                color,
                2,
            )

            cv2.putText(
                canvas,
                label,
                (x0, max(15, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

        status = (
            f"Selected: {selected} | Loaded: {loaded} | Entities: {len(annotations)}"
        )

        cv2.rectangle(
            canvas,
            (0, 0),
            (display_width, 28),
            (20, 20, 20),
            -1,
        )

        cv2.putText(
            canvas,
            status,
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(WINDOW, canvas)

        key = cv2.waitKey(0) & 0xFF

        if key in SPECIES:
            selected = SPECIES[key]
            loaded = False

        elif key == ord("l"):
            if selected not in ("pig", "slingshot"):
                loaded = not loaded

        elif key == ord("a"):
            x, y, w, h = cv2.selectROI(
                WINDOW,
                preview,
                showCrosshair=True,
                fromCenter=False,
            )

            if w <= 0 or h <= 0:
                continue

            x0 = max(0, round(x / scale_x))
            y0 = max(0, round(y / scale_y))

            x1 = min(
                width,
                round((x + w) / scale_x),
            )

            y1 = min(
                height,
                round((y + h) / scale_y),
            )

            if x1 <= x0 or y1 <= y0:
                continue

            if loaded and any(entity.get("loaded", False) for entity in annotations):
                print("A loaded bird is already annotated")
                continue

            annotations.append(
                {
                    "kind": selected,
                    "bbox": [
                        x0,
                        y0,
                        x1 - x0,
                        y1 - y0,
                    ],
                    "loaded": loaded and selected not in ("pig", "slingshot"),
                }
            )

            loaded = False

        elif key == ord("u"):
            if annotations:
                annotations.pop()

        elif key == ord("s"):
            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            payload = {
                "version": 1,
                "image": str(path),
                "width": width,
                "height": height,
                "entities": annotations,
            }

            temporary = destination.with_suffix(".tmp")

            temporary.write_text(json.dumps(payload, indent=2) + "\n")

            temporary.replace(destination)

            print(f"Saved: {destination}")

            cv2.destroyWindow(WINDOW)

            return True

        elif key == 27:
            cv2.destroyWindow(WINDOW)

            return False


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--images",
        nargs="+",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/annotations/perception"),
    )

    args = parser.parse_args()

    print("========== CONTROLS ==========")
    print("1: Red")
    print("2: Yellow")
    print("3: Blue")
    print("4: Black")
    print("5: White")
    print("6: Green")
    print("7: Terence")
    print("8: Orange")
    print("9: Pink")
    print("P: Pig")
    print("G: Slingshot")
    print("L: Toggle loaded bird")
    print("A: Draw bounding box")
    print("U: Undo")
    print("S: Save and continue")
    print("ESC: Exit without saving")

    try:
        for index, path in enumerate(
            args.images,
            start=1,
        ):
            destination = args.output / f"{index:02d}_{path.stem}.json"

            print(f"\nLabelling: {path}")

            if not label_image(path, destination):
                break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
