from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class ViewCalibration:
    width: int = 1840
    height: int = 1053
    scale: float = 1.0
    scale_tolerance: float = 0.10
    anchor_offset_x: float = 0.0
    anchor_offset_y: float = 7.5

    def __post_init__(self) -> None:
        if type(self.width) is not int or self.width <= 0:
            raise ValueError("Invalid calibrated width")

        if type(self.height) is not int or self.height <= 0:
            raise ValueError("Invalid calibrated height")

        if not isfinite(self.scale) or self.scale <= 0:
            raise ValueError("Invalid calibrated scale")

        if not isfinite(self.scale_tolerance) or not 0 <= self.scale_tolerance < 1:
            raise ValueError("Invalid scale tolerance")

        if not isfinite(self.anchor_offset_x):
            raise ValueError("Invalid horizontal anchor offset")

        if not isfinite(self.anchor_offset_y):
            raise ValueError("Invalid vertical anchor offset")

    def matches_resolution(
        self,
        width: int,
        height: int,
    ) -> bool:
        return width == self.width and height == self.height

    def matches_scale(self, scale: float) -> bool:
        if not isfinite(scale) or scale <= 0:
            return False

        return abs(scale / self.scale - 1) <= (self.scale_tolerance + 1e-12)

    def corrected_anchor(
        self,
        x: float,
        y: float,
    ) -> tuple[float, float]:
        if not isfinite(x) or not isfinite(y):
            raise ValueError("Invalid visual anchor")

        corrected_x = x + self.anchor_offset_x
        corrected_y = y + self.anchor_offset_y

        if not (0 <= corrected_x < self.width and 0 <= corrected_y < self.height):
            raise ValueError("Corrected anchor outside frame")

        return corrected_x, corrected_y
