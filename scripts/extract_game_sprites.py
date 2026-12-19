import argparse
import struct
from pathlib import Path

import cv2
import numpy as np


def decode_pvr(path: Path) -> np.ndarray:
    data = path.read_bytes()

    if len(data) < 52:
        raise ValueError(f"Invalid PVR header: {path}")

    if data[:4] != b"PVR\x03":
        raise ValueError(f"Unsupported PVR version: {path}")

    if data[8:16] != b"rgba\x04\x04\x04\x04":
        raise ValueError(f"Unsupported pixel format: {path}")

    height, width = struct.unpack_from("<II", data, 24)
    depth, surfaces, faces = struct.unpack_from("<III", data, 32)
    metadata_size = struct.unpack_from("<I", data, 48)[0]

    if min(width, height) <= 0:
        raise ValueError("Invalid texture dimensions")

    if (depth, surfaces, faces) != (1, 1, 1):
        raise ValueError("Unsupported texture layout")

    offset = 52 + metadata_size
    expected = width * height * 2

    if len(data) < offset + expected:
        raise ValueError(f"Truncated texture: {path}")

    pixels = np.frombuffer(
        data,
        dtype="<u2",
        count=width * height,
        offset=offset,
    ).reshape(height, width)

    rgba = np.empty((height, width, 4), dtype=np.uint8)

    for index, shift in enumerate((12, 8, 4, 0)):
        rgba[:, :, index] = ((pixels >> shift) & 15) * 17

    return rgba


def parse_metadata(path: Path) -> list[dict]:
    data = path.read_bytes()

    if data[:4] != b"KA3D":
        raise ValueError(f"Unsupported metadata: {path}")

    offset = data.find(b"SPRT", 8)

    if offset < 0:
        raise ValueError("Sprite section not found")

    section_size = struct.unpack_from(">I", data, offset + 4)[0]
    end = offset + 8 + section_size

    if end > len(data):
        raise ValueError("Truncated sprite section")

    offset += 8

    texture_count = struct.unpack_from(">H", data, offset)[0]
    offset += 2

    if texture_count != 1:
        raise ValueError("Expected exactly one texture")

    name_length = struct.unpack_from(">H", data, offset)[0]
    offset += 2

    texture_name = data[offset : offset + name_length].decode("ascii")
    offset += name_length

    count = struct.unpack_from(">H", data, offset)[0]
    offset += 2

    sprites = []

    for _ in range(count):
        if offset + 2 > end:
            raise ValueError("Truncated sprite name length")

        length = struct.unpack_from(">H", data, offset)[0]
        offset += 2

        if offset + length + 12 > end:
            raise ValueError("Truncated sprite record")

        name = data[offset : offset + length].decode("ascii")
        offset += length

        x, y, width, height, pivot_x, pivot_y = struct.unpack_from(
            ">6H",
            data,
            offset,
        )

        offset += 12

        sprites.append(
            {
                "name": name,
                "bbox": (x, y, width, height),
                "pivot": (pivot_x, pivot_y),
            }
        )

    print(f"Texture: {texture_name}")
    print(f"Sprite records: {count}")
    print(f"Remaining section bytes: {end - offset}")

    return sprites


def save_image(path: Path, rgba: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)

    if not cv2.imwrite(str(path), bgra):
        raise RuntimeError(f"Unable to save {path}")


def extract(path: Path, output: Path) -> None:
    print(f"\n========== {path.stem} ==========")

    atlas = decode_pvr(path)
    sprites = parse_metadata(path.with_suffix(".dat"))

    height, width = atlas.shape[:2]

    print(f"Atlas: {width}x{height}")

    destination = output / path.stem
    save_image(destination / "atlas.png", atlas)

    extracted = 0
    rejected = 0

    for sprite in sprites:
        name = sprite["name"]
        x, y, w, h = sprite["bbox"]

        if w <= 0 or h <= 0 or x + w > width or y + h > height:
            print(f"Invalid bounds: {name} {sprite['bbox']}")
            rejected += 1
            continue

        if not name.replace("_", "").isalnum():
            rejected += 1
            continue

        image = atlas[y : y + h, x : x + w].copy()

        save_image(destination / f"{name}.png", image)

        extracted += 1

        if name.startswith(("BIRD_", "PIGLETTE_")):
            print(f"{name}: {w}x{h}")

    print(f"Extracted: {extracted}")
    print(f"Rejected: {rejected}")


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--game-images",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/assets/game_sprites"),
    )

    args = parser.parse_args()

    for name in ("INGAME_BIRDS_1", "INGAME_BIRDS_2"):
        extract(
            args.game_images / f"{name}.pvr",
            args.output,
        )


if __name__ == "__main__":
    main()
