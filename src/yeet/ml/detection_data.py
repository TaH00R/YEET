from math import log
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import (
    normalize,
    pil_to_tensor,
)

CLASSES = (
    "red",
    "yellow",
    "blue",
    "black",
    "white",
    "green",
    "terence",
    "orange",
    "pink",
    "pig",
)


def draw_gaussian(heatmap, x, y, radius):
    height, width = heatmap.shape

    x0 = max(0, x - radius)
    y0 = max(0, y - radius)

    x1 = min(width, x + radius + 1)
    y1 = min(height, y + radius + 1)

    ys = torch.arange(y0, y1, dtype=torch.float32) - y
    xs = torch.arange(x0, x1, dtype=torch.float32) - x

    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    sigma = max(radius / 3, 0.5)

    gaussian = torch.exp(-(xx.square() + yy.square()) / (2 * sigma**2))

    region = heatmap[y0:y1, x0:x1]

    torch.maximum(
        region,
        gaussian,
        out=region,
    )


def encode_targets(labels, size=384, stride=4):
    grid = size // stride

    heatmap = torch.zeros(
        (len(CLASSES), grid, grid),
        dtype=torch.float32,
    )

    regression = torch.zeros(
        (4, grid, grid),
        dtype=torch.float32,
    )

    mask = torch.zeros(
        (grid, grid),
        dtype=torch.float32,
    )

    ordered = sorted(
        labels,
        key=lambda label: label[3] * label[4],
    )

    for class_id, cx, cy, width, height in ordered:
        cx *= grid
        cy *= grid

        width *= grid
        height *= grid

        if min(width, height) <= 0:
            raise ValueError("Invalid detection dimensions")

        x = min(grid - 1, max(0, int(cx)))
        y = min(grid - 1, max(0, int(cy)))

        if mask[y, x] > 0:
            continue

        radius = max(
            1,
            min(4, int(min(width, height) / 4)),
        )

        draw_gaussian(
            heatmap[class_id],
            x,
            y,
            radius,
        )

        regression[:, y, x] = torch.tensor(
            (
                cx - x,
                cy - y,
                log(width),
                log(height),
            ),
            dtype=torch.float32,
        )

        mask[y, x] = 1

    return heatmap, regression, mask


class DetectionDataset(Dataset):
    def __init__(self, root, paths=None, size=384):
        self.root = Path(root)
        self.size = size

        self.paths = (
            list(paths)
            if paths is not None
            else sorted((self.root / "images" / "train").glob("*.jpg"))
        )

        if not self.paths:
            raise ValueError(f"No detection images: {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]

        label_path = self.root / "labels" / "train" / f"{path.stem}.txt"

        labels = []

        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue

            class_id, cx, cy, width, height = line.split()

            class_id = int(class_id)

            if not 0 <= class_id < len(CLASSES):
                raise ValueError(f"Unsupported class: {class_id}")

            labels.append(
                (
                    class_id,
                    float(cx),
                    float(cy),
                    float(width),
                    float(height),
                )
            )

        with Image.open(path) as source:
            image = source.convert("RGB")

        if image.size != (self.size, self.size):
            raise ValueError(f"Unexpected image size: {path}")

        tensor = pil_to_tensor(image).float().div_(255)

        tensor = normalize(
            tensor,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

        return tensor, encode_targets(
            labels,
            size=self.size,
        )
