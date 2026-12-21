import torch
from torch.nn import functional as F
from torchvision.ops import batched_nms


def decode_detections(
    logits,
    geometry,
    stride=4,
    threshold=0.05,
    topk=100,
    nms_threshold=0.40,
):
    probabilities = logits.sigmoid()

    local_maxima = F.max_pool2d(
        probabilities,
        kernel_size=3,
        stride=1,
        padding=1,
    )

    probabilities = probabilities.masked_fill(
        probabilities != local_maxima,
        0,
    )

    batch, _classes, height, width = probabilities.shape

    flattened = probabilities.reshape(batch, -1)

    scores, indices = torch.topk(
        flattened,
        k=min(topk, flattened.shape[1]),
        dim=1,
    )

    spatial_size = height * width

    output = []

    for batch_index in range(batch):
        selected = scores[batch_index] >= threshold

        confidence = scores[batch_index][selected]
        locations = indices[batch_index][selected]

        labels = locations // spatial_size

        spatial = locations % spatial_size

        ys = spatial // width
        xs = spatial % width

        values = geometry[batch_index].permute(1, 2, 0)[ys, xs]

        center_x = (xs + values[:, 0]) * stride
        center_y = (ys + values[:, 1]) * stride

        box_width = values[:, 2].clamp(-4, 6).exp() * stride
        box_height = values[:, 3].clamp(-4, 6).exp() * stride

        boxes = torch.stack(
            (
                center_x - box_width / 2,
                center_y - box_height / 2,
                center_x + box_width / 2,
                center_y + box_height / 2,
            ),
            dim=1,
        )

        boxes[:, (0, 2)] = boxes[:, (0, 2)].clamp(0, width * stride)

        boxes[:, (1, 3)] = boxes[:, (1, 3)].clamp(0, height * stride)

        valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])

        boxes = boxes[valid]
        confidence = confidence[valid]
        labels = labels[valid]

        keep = batched_nms(
            boxes,
            confidence,
            labels,
            nms_threshold,
        )

        output.append(
            {
                "boxes": boxes[keep],
                "scores": confidence[keep],
                "labels": labels[keep],
            }
        )

    return output
