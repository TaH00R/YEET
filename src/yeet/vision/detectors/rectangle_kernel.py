import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def largest_rectangle_kernel(
    mask,
    min_area,
    min_side,
    max_aspect_ratio,
):
    rows, columns = mask.shape

    heights = np.zeros(columns, dtype=np.int32)
    stack_left = np.empty(columns, dtype=np.int32)
    stack_height = np.empty(columns, dtype=np.int32)

    best_x = -1
    best_y = -1
    best_width = 0
    best_height = 0
    best_area = 0

    for row in range(rows):
        for column in range(columns):
            if mask[row, column] != 0:
                heights[column] += 1
            else:
                heights[column] = 0

        stack_size = 0

        for index in range(columns + 1):
            current = 0

            if index < columns:
                current = heights[index]

            start = index

            while stack_size > 0 and stack_height[stack_size - 1] > current:
                stack_size -= 1

                left = stack_left[stack_size]
                height = stack_height[stack_size]

                start = left
                width = index - left

                if height < min_side:
                    continue

                if width < min_side:
                    continue

                area = width * height

                if area < min_area:
                    continue

                short_side = min(width, height)
                long_side = max(width, height)

                aspect = long_side / short_side

                if aspect > max_aspect_ratio:
                    continue

                if area > best_area:
                    best_x = left
                    best_y = row - height + 1
                    best_width = width
                    best_height = height
                    best_area = area

            if current > 0 and (
                stack_size == 0 or stack_height[stack_size - 1] < current
            ):
                stack_left[stack_size] = start
                stack_height[stack_size] = current
                stack_size += 1

    return (
        best_x,
        best_y,
        best_width,
        best_height,
    )
