from pathlib import Path

import cv2
import numpy as np


def reference_size(directory: Path) -> tuple[int, int] | None:
    path = directory.parent / "references/states/victory.png"

    if not path.exists():
        return None

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise RuntimeError("Unable to read UI reference")

    return image.shape[1], image.shape[0]


def template_variants(
    template: np.ndarray,
    frame_shape: tuple[int, ...],
    reference: tuple[int, int] | None,
) -> tuple[np.ndarray, ...]:
    if reference is None:
        return (template,)

    height, width = frame_shape[:2]
    reference_width, reference_height = reference

    sx = width / reference_width
    sy = height / reference_height

    th, tw = template.shape

    sizes = dict.fromkeys(
        (
            (tw, th),
            (round(tw * sx), round(th * sy)),
            (round(tw * sy), round(th * sy)),
            (round(tw * sx), round(th * sx)),
        )
    )

    variants = []

    for w, h in sizes:
        if w <= 0 or h <= 0:
            continue

        if (w, h) == (tw, th):
            variants.append(template)
            continue

        variants.append(
            cv2.resize(
                template,
                (w, h),
                interpolation=(
                    cv2.INTER_AREA if w <= tw and h <= th else cv2.INTER_LINEAR
                ),
            )
        )

    return tuple(variants)


def match_ui_template(
    region: np.ndarray,
    template: np.ndarray,
    frame_shape: tuple[int, ...],
    reference: tuple[int, int] | None,
):
    best = None

    for variant in template_variants(
        template,
        frame_shape,
        reference,
    ):
        h, w = variant.shape

        if h > region.shape[0] or w > region.shape[1]:
            continue

        scores = cv2.matchTemplate(
            region,
            variant,
            cv2.TM_CCOEFF_NORMED,
        )

        _, confidence, _, location = cv2.minMaxLoc(scores)

        if best is None or confidence > best[0]:
            best = float(confidence), location, (w, h)

    return best
