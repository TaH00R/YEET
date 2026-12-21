from math import ceil

import torch
from PIL import Image
from torchvision.ops import batched_nms
from torchvision.transforms.functional import normalize, pil_to_tensor

from yeet.ml.detection_decoder import decode_detections


def axis_windows(length, size, overlap):
    if not 0 <= overlap < size:
        raise ValueError("Invalid tile overlap")

    if length <= size:
        return [(0, 0, length)]

    span = length - size

    intervals = ceil(
        span / (size - overlap)
    )

    positions = [
        round(index * span / intervals)
        for index in range(intervals + 1)
    ]

    windows = []

    for index, start in enumerate(positions):
        left = (
            0
            if index == 0
            else (positions[index - 1] + size + start) / 2
        )

        right = (
            length
            if index == len(positions) - 1
            else (start + size + positions[index + 1]) / 2
        )

        windows.append((start, left, right))

    return windows


def create_tiles(image, size=384, overlap=96):
    horizontal = axis_windows(
        image.width,
        size,
        overlap,
    )

    vertical = axis_windows(
        image.height,
        size,
        overlap,
    )

    tiles = []

    for y, top, bottom in vertical:
        for x, left, right in horizontal:
            crop = image.crop(
                (
                    x,
                    y,
                    min(x + size, image.width),
                    min(y + size, image.height),
                )
            )

            canvas = Image.new(
                "RGB",
                (size, size),
                (124, 116, 104),
            )

            canvas.paste(crop, (0, 0))

            tensor = pil_to_tensor(canvas).float().div_(255)

            tensor = normalize(
                tensor,
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            )

            tiles.append(
                {
                    "tensor": tensor,
                    "offset": (x, y),
                    "ownership": (
                        left,
                        top,
                        right,
                        bottom,
                    ),
                }
            )

    return tiles


def merge_tile_predictions(
    tiles,
    predictions,
    width,
    height,
    nms_threshold=0.40,
):
    all_boxes = []
    all_scores = []
    all_labels = []

    for tile, prediction in zip(
        tiles,
        predictions,
        strict=True,
    ):
        x, y = tile["offset"]

        boxes = prediction["boxes"]

        offset = boxes.new_tensor(
            [x, y, x, y]
        )

        boxes = boxes + offset

        center_x = (boxes[:, 0] + boxes[:, 2]) / 2
        center_y = (boxes[:, 1] + boxes[:, 3]) / 2

        left, top, right, bottom = tile["ownership"]

        selected = (
            (center_x >= left)
            & (center_x < right)
            & (center_y >= top)
            & (center_y < bottom)
        )

        boxes = boxes[selected]
        scores = prediction["scores"][selected]
        labels = prediction["labels"][selected]

        boxes[:, (0, 2)] = boxes[:, (0, 2)].clamp(
            0, width
        )

        boxes[:, (1, 3)] = boxes[:, (1, 3)].clamp(
            0, height
        )

        valid = (
            (boxes[:, 2] > boxes[:, 0])
            & (boxes[:, 3] > boxes[:, 1])
        )

        all_boxes.append(boxes[valid])
        all_scores.append(scores[valid])
        all_labels.append(labels[valid])

    boxes = torch.cat(all_boxes)
    scores = torch.cat(all_scores)
    labels = torch.cat(all_labels)

    keep = batched_nms(
        boxes,
        scores,
        labels,
        nms_threshold,
    )

    return {
        "boxes": boxes[keep],
        "scores": scores[keep],
        "labels": labels[keep],
        "tile_count": len(tiles),
    }


@torch.inference_mode()
def detect_image(
    model,
    image,
    device,
    size=384,
    overlap=96,
    batch_size=16,
    threshold=0.30,
):
    tiles = create_tiles(
        image,
        size=size,
        overlap=overlap,
    )

    predictions = []

    for start in range(0, len(tiles), batch_size):
        batch = tiles[start:start + batch_size]

        tensors = torch.stack(
            [tile["tensor"] for tile in batch]
        ).to(device)

        logits, geometry = model(tensors)

        detections = decode_detections(
            logits,
            geometry,
            stride=model.stride,
            threshold=threshold,
        )

        predictions.extend(detections)

    return merge_tile_predictions(
        tiles,
        predictions,
        image.width,
        image.height,
    )
