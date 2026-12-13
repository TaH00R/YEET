import argparse
import json
from pathlib import Path

import cv2


class FlightAnnotator:
    def __init__(self, directory):
        self.directory = directory
        self.metadata = json.loads((directory / "metadata.json").read_text())

        self.frames = self.metadata["frames"]
        self.index = 0
        self.annotations = {}
        self.output = directory / "annotations.json"

        if self.output.exists():
            existing = json.loads(self.output.read_text())

            self.annotations = {
                item["index"]: (item["x"], item["y"])
                for item in existing["observations"]
            }

        self.window = "YEET Flight Annotator"

    def on_mouse(self, event, x, y, flags, parameter):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.annotations[self.index] = (x, y)

    def render(self):
        frame = self.frames[self.index]

        image = cv2.imread(str(self.directory / frame["filename"]))

        if image is None:
            raise RuntimeError("Failed to load frame")

        point = self.annotations.get(self.index)

        if point is not None:
            cv2.circle(
                image,
                point,
                8,
                (0, 255, 0),
                2,
            )

            cv2.drawMarker(
                image,
                point,
                (0, 255, 0),
                cv2.MARKER_CROSS,
                18,
                1,
            )

        text = (
            f"Frame {self.index + 1}/{len(self.frames)} | "
            f"Time {frame['time']:.3f}s | "
            f"Labels {len(self.annotations)}"
        )

        cv2.putText(
            image,
            text,
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            4,
        )

        cv2.putText(
            image,
            text,
            (15, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )

        return image

    def save(self):
        observations = []

        for index, point in sorted(self.annotations.items()):
            observations.append(
                {
                    "index": index,
                    "time": self.frames[index]["time"],
                    "x": point[0],
                    "y": point[1],
                }
            )

        self.output.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "coordinate_system": "screen",
                    "observations": observations,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        print(f"Saved {len(observations)} observations to {self.output}")

    def run(self):
        if not self.frames:
            raise ValueError("Recording contains no frames")

        cv2.namedWindow(
            self.window,
            cv2.WINDOW_AUTOSIZE,
        )

        cv2.setMouseCallback(
            self.window,
            self.on_mouse,
        )

        try:
            while True:
                cv2.imshow(
                    self.window,
                    self.render(),
                )

                key = cv2.waitKey(30) & 0xFF

                if key in (ord("d"), ord(" ")):
                    self.index = min(
                        self.index + 1,
                        len(self.frames) - 1,
                    )

                elif key == ord("a"):
                    self.index = max(0, self.index - 1)

                elif key == ord("e"):
                    self.index = min(
                        self.index + 5,
                        len(self.frames) - 1,
                    )

                elif key == ord("q"):
                    self.index = max(0, self.index - 5)

                elif key == ord("x"):
                    self.annotations.pop(self.index, None)

                elif key == ord("s"):
                    self.save()

                elif key == 27:
                    break

        finally:
            self.save()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "directory",
        type=Path,
    )

    args = parser.parse_args()

    FlightAnnotator(args.directory).run()


if __name__ == "__main__":
    main()
