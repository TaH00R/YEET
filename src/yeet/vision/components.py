from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from yeet.vision.segmentation import validate_mask


@dataclass(frozen=True, slots=True)
class Component:
    label: int
    x: int
    y: int
    width: int
    height: int
    area: int
    center_x: float
    center_y: float

    @property
    def aspect_ratio(self) -> float:
        return self.width / self.height

    @property
    def fill_ratio(self) -> float:
        return self.area / (self.width * self.height)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.width, self.height

    @property
    def center(self) -> tuple[float, float]:
        return self.center_x, self.center_y


@dataclass(frozen=True, slots=True)
class ComponentResult:
    labels: np.ndarray
    components: tuple[Component, ...]

    @property
    def count(self) -> int:
        return len(self.components)


def validate_connectivity(connectivity: int) -> None:
    if isinstance(connectivity, bool) or not isinstance(
        connectivity, (int, np.integer)
    ):
        raise TypeError("Connectivity must be an integer")

    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8")


def connected_components_bfs(
    mask: np.ndarray,
    connectivity: int = 8,
) -> ComponentResult:
    validate_mask(mask)
    validate_connectivity(connectivity)

    height, width = mask.shape

    labels = np.zeros(
        (height, width),
        dtype=np.int32,
    )

    offsets = [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
    ]

    if connectivity == 8:
        offsets.extend(
            [
                (-1, -1),
                (-1, 1),
                (1, -1),
                (1, 1),
            ]
        )

    components = []
    label = 0

    for start_y in range(height):
        for start_x in range(width):
            if mask[start_y, start_x] == 0:
                continue

            if labels[start_y, start_x] != 0:
                continue

            label += 1

            queue = deque([(start_y, start_x)])

            labels[start_y, start_x] = label

            min_x = max_x = start_x
            min_y = max_y = start_y

            area = 0
            sum_x = 0
            sum_y = 0

            while queue:
                y, x = queue.popleft()

                area += 1
                sum_x += x
                sum_y += y

                min_x = min(min_x, x)
                max_x = max(max_x, x)

                min_y = min(min_y, y)
                max_y = max(max_y, y)

                for dy, dx in offsets:
                    ny = y + dy
                    nx = x + dx

                    if not (0 <= ny < height and 0 <= nx < width):
                        continue

                    if mask[ny, nx] == 0:
                        continue

                    if labels[ny, nx] != 0:
                        continue

                    labels[ny, nx] = label

                    queue.append((ny, nx))

            components.append(
                Component(
                    label=label,
                    x=min_x,
                    y=min_y,
                    width=max_x - min_x + 1,
                    height=max_y - min_y + 1,
                    area=area,
                    center_x=sum_x / area,
                    center_y=sum_y / area,
                )
            )

    return ComponentResult(
        labels=labels,
        components=tuple(components),
    )


def connected_components(
    mask: np.ndarray,
    connectivity: int = 8,
) -> ComponentResult:
    validate_mask(mask)
    validate_connectivity(connectivity)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask,
        connectivity=int(connectivity),
        ltype=cv2.CV_32S,
    )

    components = []

    for label in range(1, count):
        x, y, width, height, area = stats[label]

        center_x, center_y = centroids[label]

        components.append(
            Component(
                label=label,
                x=int(x),
                y=int(y),
                width=int(width),
                height=int(height),
                area=int(area),
                center_x=float(center_x),
                center_y=float(center_y),
            )
        )

    return ComponentResult(
        labels=labels,
        components=tuple(components),
    )
