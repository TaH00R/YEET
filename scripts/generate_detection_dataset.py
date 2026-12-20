import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps

from yeet.vision.sprite_registry import SPECIES, SpriteRegistry, SpriteState

REAL_ROOT = Path("data/detection/real")
BACKGROUND_ROOT = Path("data/detection/backgrounds")
SPRITE_ROOT = Path("data/assets/game_sprites")

TRAIN_STATES = (
    SpriteState.IDLE,
    SpriteState.BLINK,
    SpriteState.FLYING,
)


def collect_backgrounds(level, limit):
    manifest = json.loads((REAL_ROOT / "manifest.json").read_text())

    samples = [
        (identity, sample)
        for identity, sample in manifest["samples"].items()
        if sample["split"] == "train" and sample["level"] == level
    ]

    if not samples:
        raise ValueError(f"No training frames registered for {level}")

    BACKGROUND_ROOT.mkdir(parents=True, exist_ok=True)

    saved = 0

    try:
        for identity, sample in samples[:limit]:
            image = cv2.imread(str(REAL_ROOT / sample["image"]))

            if image is None:
                raise ValueError(f"Unable to read {sample['image']}")

            height, width = image.shape[:2]
            scale = min(1.0, 1400 / width, 800 / height)

            preview = cv2.resize(
                image,
                (round(width * scale), round(height * scale)),
            )

            print("Select object-free background regions.")
            print("Space/Enter: confirm region | ESC: finish")

            regions = cv2.selectROIs(
                "YEET Background Collection",
                preview,
                showCrosshair=True,
                fromCenter=False,
            )

            for x, y, w, h in regions:
                x0 = max(0, round(x / scale))
                y0 = max(0, round(y / scale))

                x1 = min(width, round((x + w) / scale))
                y1 = min(height, round((y + h) / scale))

                if min(x1 - x0, y1 - y0) < 96:
                    continue

                crop = image[y0:y1, x0:x1]

                destination = BACKGROUND_ROOT / (f"{identity}_{x0}_{y0}_{x1}_{y1}.png")

                if not cv2.imwrite(str(destination), crop):
                    raise OSError(f"Unable to save {destination}")

                saved += 1

    finally:
        cv2.destroyAllWindows()

    print(f"Background crops saved: {saved}")


def load_bank():
    registry = SpriteRegistry(SPRITE_ROOT)
    bank = {}

    for species in SPECIES:
        images = []

        for sprite in registry.get(species, TRAIN_STATES):
            rgb = np.ascontiguousarray(sprite.image[:, :, ::-1])

            image = Image.fromarray(rgb).convert("RGBA")
            image.putalpha(Image.fromarray(sprite.mask))

            images.append((sprite.name, image))

        if not images:
            raise ValueError(f"No training sprites for {species}")

        bank[species] = images

    return bank


def transform_sprite(image, rng):
    scale = float(rng.uniform(0.30, 0.75))
    angle = float(rng.uniform(-35, 35))

    width = max(4, round(image.width * scale))
    height = max(4, round(image.height * scale))

    transformed = image.resize(
        (width, height),
        Image.Resampling.LANCZOS,
    )

    transformed = transformed.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        expand=True,
    )

    alpha = transformed.getchannel("A")
    bounds = alpha.getbbox()

    if bounds is None:
        return None

    return transformed.crop(bounds)


def proposal_position(rng, size, width, height, objects):
    max_x = size - width
    max_y = size - height

    if objects and rng.random() < 0.40:
        reference = objects[int(rng.integers(len(objects)))]

        rx, ry, rw, rh = reference["placement"]

        x = rx + rw // 2 - width // 2
        y = ry + rh // 2 - height // 2

        x += int(rng.uniform(-width, width))
        y += int(rng.uniform(-height, height))

        return (
            min(max(x, 0), max_x),
            min(max(y, 0), max_y),
        )

    return (
        int(rng.integers(0, max_x + 1)),
        int(rng.integers(0, max_y + 1)),
    )


def place_sprite(canvas, owner, objects, sprite, metadata, rng):
    size = canvas.width
    width, height = sprite.size

    if width > size or height > size:
        return False

    mask = np.asarray(sprite.getchannel("A")) >= 128
    area = int(np.count_nonzero(mask))

    if area < 16:
        return False

    for _ in range(24):
        x, y = proposal_position(
            rng,
            size,
            width,
            height,
            objects,
        )

        region = owner[y : y + height, x : x + width]

        affected, counts = np.unique(
            region[mask],
            return_counts=True,
        )

        losses = {
            int(identity): int(count)
            for identity, count in zip(affected, counts, strict=True)
            if identity >= 0
        }

        if any(
            (objects[identity]["visible"] - loss) / objects[identity]["area"] < 0.45
            for identity, loss in losses.items()
        ):
            continue

        for identity, loss in losses.items():
            objects[identity]["visible"] -= loss

        object_id = len(objects)

        canvas.alpha_composite(sprite, (x, y))
        region[mask] = object_id

        objects.append(
            {
                **metadata,
                "placement": (x, y, width, height),
                "area": area,
                "visible": area,
            }
        )

        return True

    return False


def extract_annotations(owner, objects):
    annotations = []

    for identity, item in enumerate(objects):
        ys, xs = np.where(owner == identity)

        if len(xs) == 0:
            raise RuntimeError("Placed entity disappeared")

        visibility = len(xs) / item["area"]

        if visibility < 0.45:
            raise RuntimeError("Entity visibility below threshold")

        x0 = int(xs.min())
        y0 = int(ys.min())
        x1 = int(xs.max()) + 1
        y1 = int(ys.max()) + 1

        annotations.append(
            {
                "kind": item["kind"],
                "bbox": [x0, y0, x1 - x0, y1 - y0],
                "source_sprite": item["source_sprite"],
                "visibility": round(visibility, 6),
            }
        )

    return annotations


def generate_patch(bank, background, size, rng):
    canvas = ImageOps.fit(
        background,
        (size, size),
        method=Image.Resampling.BICUBIC,
    ).convert("RGBA")

    if rng.random() < 0.5:
        canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    owner = np.full(
        (size, size),
        -1,
        dtype=np.int16,
    )

    objects = []

    target = 0 if rng.random() < 0.10 else int(rng.integers(2, 10))

    for _ in range(target):
        kind = SPECIES[int(rng.integers(len(SPECIES)))]
        candidates = bank[kind]

        name, image = candidates[int(rng.integers(len(candidates)))]

        sprite = transform_sprite(image, rng)

        if sprite is None:
            continue

        place_sprite(
            canvas,
            owner,
            objects,
            sprite,
            {
                "kind": kind,
                "source_sprite": name,
            },
            rng,
        )

    return canvas.convert("RGB"), extract_annotations(owner, objects)


def generate_dataset(output, count, size, seed):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}")

    background_paths = sorted(BACKGROUND_ROOT.glob("*.png"))

    if not background_paths:
        raise ValueError("No verified background crops")

    backgrounds = []

    for path in background_paths:
        with Image.open(path) as image:
            backgrounds.append((path.name, image.convert("RGB")))

    bank = load_bank()

    image_dir = output / "images"
    annotation_dir = output / "annotations"

    image_dir.mkdir(parents=True, exist_ok=True)
    annotation_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)

    counts = Counter()
    dimensions = []
    visibility_values = []

    negatives = 0
    occluded = 0

    start = perf_counter()

    with (output / "manifest.jsonl").open("w") as manifest:
        for index in range(count):
            name = f"{index:08d}"

            background_name, background = backgrounds[
                int(rng.integers(len(backgrounds)))
            ]

            image, annotations = generate_patch(
                bank,
                background,
                size,
                rng,
            )

            image_path = image_dir / f"{name}.jpg"
            annotation_path = annotation_dir / f"{name}.json"

            image.save(image_path, quality=95)

            payload = {
                "version": 1,
                "width": size,
                "height": size,
                "entities": annotations,
                "background": background_name,
                "seed": seed,
                "index": index,
            }

            annotation_path.write_text(json.dumps(payload, indent=2) + "\n")

            manifest.write(
                json.dumps(
                    {
                        "image": f"images/{name}.jpg",
                        "annotation": f"annotations/{name}.json",
                        "split": "train",
                        "source": "synthetic",
                    }
                )
                + "\n"
            )

            if not annotations:
                negatives += 1

            for entity in annotations:
                counts[entity["kind"]] += 1

                dimensions.append((entity["bbox"][2], entity["bbox"][3]))

                visibility_values.append(entity["visibility"])

                if entity["visibility"] < 0.95:
                    occluded += 1

    elapsed = perf_counter() - start

    configuration = {
        "version": 1,
        "classes": list(SPECIES) + ["slingshot"],
        "count": count,
        "size": size,
        "seed": seed,
        "split": "train",
        "backgrounds": [path.name for path in background_paths],
    }

    (output / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")

    total = sum(counts.values())

    print("\n========== SYNTHETIC DATASET ==========")
    print(f"Images: {count}")
    print(f"Backgrounds: {len(backgrounds)}")
    print(f"Negative samples: {negatives}")
    print(f"Annotations: {total}")
    print(f"Occluded entities: {occluded}")
    print(f"Elapsed: {elapsed:.3f}s")
    print(f"Throughput: {count / elapsed:.2f} images/s")
    print(f"Output: {output}")

    if total:
        sizes = np.asarray(dimensions)

        print(f"Mean bbox width: {sizes[:, 0].mean():.2f}")
        print(f"Mean bbox height: {sizes[:, 1].mean():.2f}")
        print(f"Mean visibility: {np.mean(visibility_values):.4f}")
        print(f"Occlusion rate: {100 * occluded / total:.2f}%")

    print("\n========== CLASS DISTRIBUTION ==========")

    for species in SPECIES:
        print(f"{species:12s}: {counts[species]}")


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect = subparsers.add_parser("collect")
    collect.add_argument("--level", required=True)
    collect.add_argument("--limit", type=int, default=1)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--count", type=int, default=1000)
    generate.add_argument("--size", type=int, default=384)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/synthetic/pilot"),
    )

    args = parser.parse_args()

    if args.command == "collect":
        if args.limit <= 0:
            parser.error("Limit must be positive")

        collect_backgrounds(args.level, args.limit)

    else:
        if args.count <= 0 or args.size < 128:
            parser.error("Invalid dataset dimensions")

        generate_dataset(
            args.output,
            args.count,
            args.size,
            args.seed,
        )


if __name__ == "__main__":
    main()
