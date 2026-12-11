from pathlib import Path

import cv2


def main() -> None:
    references = Path("data/references")
    output = Path("data/templates")

    output.mkdir(parents=True, exist_ok=True)

    regions = {
        "resume": ("paused.png", (38, 22, 83, 94)),
        "pause": ("playing.png", (40, 29, 115, 106)),
    }

    for name, (filename, bounds) in regions.items():
        image = cv2.imread(str(references / filename))

        if image is None:
            raise RuntimeError(f"Unable to load {filename}")

        x1, y1, x2, y2 = bounds

        template = image[y1:y2, x1:x2]

        destination = output / f"{name}.png"

        if not cv2.imwrite(str(destination), template):
            raise RuntimeError(f"Unable to save {destination}")

        print(f"Saved {destination}: {template.shape}")


if __name__ == "__main__":
    main()
