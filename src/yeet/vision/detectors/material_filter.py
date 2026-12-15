from dataclasses import dataclass

import cv2
import numpy as np

from yeet.vision.detectors.materials import MaterialSegmentation


@dataclass(frozen=True, slots=True)
class ComponentFilterConfig:
    min_area: int = 40
    max_area_fraction: float = 0.12
    max_width_fraction: float = 0.55
    max_height_fraction: float = 0.70
    closing_size: int = 3

    def __post_init__(self):
        if self.min_area < 1:
            raise ValueError("Minimum area must be positive")

        for value in (
            self.max_area_fraction,
            self.max_width_fraction,
            self.max_height_fraction,
        ):
            if not 0 < value <= 1:
                raise ValueError("Invalid component fraction")

        if self.closing_size < 1 or self.closing_size % 2 == 0:
            raise ValueError("Closing size must be positive and odd")


@dataclass(frozen=True, slots=True)
class MaterialFilterConfig:
    wood: ComponentFilterConfig = ComponentFilterConfig(
        min_area=40,
        max_area_fraction=0.12,
    )

    stone: ComponentFilterConfig = ComponentFilterConfig(
        min_area=40,
        max_area_fraction=0.10,
    )

    ice: ComponentFilterConfig = ComponentFilterConfig(
        min_area=40,
        max_area_fraction=0.08,
        max_width_fraction=0.45,
        max_height_fraction=0.60,
    )

    exclude_hud: bool = True
    algorithm: int = cv2.CCL_GRANA
    crop: bool = True


def validate_mask(mask: np.ndarray) -> None:
    if mask.ndim != 2:
        raise ValueError("Expected a two-dimensional mask")

    if mask.dtype != np.uint8:
        raise ValueError("Expected uint8 mask")

    if mask.size == 0:
        raise ValueError("Empty mask")


def clear_hud(mask: np.ndarray) -> None:
    height, width = mask.shape

    mask[
        : round(height * 0.15),
        : round(width * 0.17),
    ] = 0

    mask[
        : round(height * 0.25),
        round(width * 0.87) :,
    ] = 0

    mask[
        round(height * 0.85) :,
        : round(width * 0.09),
    ] = 0


def exclude_hud(mask: np.ndarray) -> np.ndarray:
    validate_mask(mask)

    result = mask.copy()
    clear_hud(result)

    return result


def filter_components(
    mask: np.ndarray,
    config: ComponentFilterConfig,
    *,
    algorithm: int = cv2.CCL_GRANA,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    validate_mask(mask)

    height, width = image_shape if image_shape is not None else mask.shape

    if cv2.countNonZero(mask) == 0:
        return np.zeros_like(mask)

    count, labels, stats, _ = cv2.connectedComponentsWithStatsWithAlgorithm(
        mask,
        8,
        cv2.CV_32S,
        algorithm,
    )

    components = stats[1:]

    areas = components[:, cv2.CC_STAT_AREA]
    widths = components[:, cv2.CC_STAT_WIDTH]
    heights = components[:, cv2.CC_STAT_HEIGHT]

    valid = (
        (areas >= config.min_area)
        & (areas <= width * height * config.max_area_fraction)
        & (widths <= width * config.max_width_fraction)
        & (heights <= height * config.max_height_fraction)
    )

    if not np.any(valid):
        return np.zeros_like(mask)

    keep = np.zeros(count, dtype=np.uint8)
    keep[1:] = valid.astype(np.uint8) * 255

    retained = components[valid]

    x0 = int(retained[:, cv2.CC_STAT_LEFT].min())
    y0 = int(retained[:, cv2.CC_STAT_TOP].min())

    x1 = int((retained[:, cv2.CC_STAT_LEFT] + retained[:, cv2.CC_STAT_WIDTH]).max())

    y1 = int((retained[:, cv2.CC_STAT_TOP] + retained[:, cv2.CC_STAT_HEIGHT]).max())

    result = np.zeros_like(mask)

    result[y0:y1, x0:x1] = keep[labels[y0:y1, x0:x1]]

    return result


def foreground_bounds(
    mask: np.ndarray,
    padding: int = 0,
) -> tuple[int, int, int, int] | None:
    validate_mask(mask)

    x, y, width, height = cv2.boundingRect(mask)

    if width == 0 or height == 0:
        return None

    image_height, image_width = mask.shape

    return (
        max(0, x - padding),
        max(0, y - padding),
        min(image_width, x + width + padding),
        min(image_height, y + height + padding),
    )


class MaterialFilter:
    def __init__(
        self,
        config: MaterialFilterConfig | None = None,
    ) -> None:
        self.config = config or MaterialFilterConfig()

        self._kernels = {
            size: cv2.getStructuringElement(
                cv2.MORPH_RECT,
                (size, size),
            )
            for size in {
                self.config.wood.closing_size,
                self.config.stone.closing_size,
                self.config.ice.closing_size,
            }
        }

    def filter_mask(
        self,
        mask: np.ndarray,
        config: ComponentFilterConfig,
    ) -> np.ndarray:
        validate_mask(mask)

        result = exclude_hud(mask) if self.config.exclude_hud else mask.copy()

        image_shape = result.shape

        result = filter_components(
            result,
            config,
            algorithm=self.config.algorithm,
        )

        if config.closing_size == 1:
            return result

        if self.config.crop:
            bounds = foreground_bounds(
                result,
                padding=config.closing_size * 2,
            )

            if bounds is None:
                return result

            x0, y0, x1, y1 = bounds
        else:
            height, width = result.shape
            x0, y0, x1, y1 = 0, 0, width, height

        cropped = result[y0:y1, x0:x1]

        closed = cv2.morphologyEx(
            cropped,
            cv2.MORPH_CLOSE,
            self._kernels[config.closing_size],
        )

        filtered = filter_components(
            closed,
            config,
            algorithm=self.config.algorithm,
            image_shape=image_shape,
        )

        result.fill(0)
        result[y0:y1, x0:x1] = filtered

        if self.config.exclude_hud:
            clear_hud(result)

        return result

    def apply(
        self,
        segmentation: MaterialSegmentation,
    ) -> MaterialSegmentation:
        return MaterialSegmentation(
            wood=self.filter_mask(
                segmentation.wood,
                self.config.wood,
            ),
            stone=self.filter_mask(
                segmentation.stone,
                self.config.stone,
            ),
            ice=self.filter_mask(
                segmentation.ice,
                self.config.ice,
            ),
        )
