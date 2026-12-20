import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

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
    "slingshot",
)

SPLITS = ("train", "val", "test")


def save_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def load_manifest(root):
    path = root / "manifest.json"

    if not path.exists():
        return {
            "version": 1,
            "classes": list(CLASSES),
            "samples": {},
        }

    manifest = json.loads(path.read_text())

    if manifest["classes"] != list(CLASSES):
        raise ValueError("Dataset class order mismatch")

    return manifest


def image_identity(image):
    digest = hashlib.sha256()
    digest.update(f"{image.width}x{image.height}:RGB:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def add_images(root, level, split, paths):
    manifest = load_manifest(root)
    samples = manifest["samples"]

    existing_splits = {
        sample["split"] for sample in samples.values() if sample["level"] == level
    }

    if existing_splits and existing_splits != {split}:
        raise ValueError(f"Level {level} already belongs to {existing_splits}")

    image_dir = root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    added = 0
    duplicates = 0

    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")

        identity = image_identity(image)

        if identity in samples:
            previous = samples[identity]

            if previous["split"] != split or previous["level"] != level:
                raise ValueError(
                    f"Duplicate image assigned to a different level or split: {path}"
                )

            duplicates += 1
            continue

        destination = image_dir / f"{identity}.png"
        image.save(destination)

        samples[identity] = {
            "image": f"images/{identity}.png",
            "annotation": f"annotations/{identity}.json",
            "level": level,
            "split": split,
            "width": image.width,
            "height": image.height,
            "source": str(path.resolve()),
        }

        added += 1

    save_json(root / "manifest.json", manifest)

    print("========== DATASET REGISTRATION ==========")
    print(f"Level: {level}")
    print(f"Split: {split}")
    print(f"Added: {added}")
    print(f"Duplicates: {duplicates}")
    print(f"Total: {len(samples)}")


def validate_annotation(path, sample):
    data = json.loads(path.read_text())

    width = sample["width"]
    height = sample["height"]

    if data["width"] != width or data["height"] != height:
        raise ValueError("Annotation dimensions differ")

    counts = Counter()
    boxes = set()
    loaded = 0

    for entity in data["entities"]:
        kind = entity["kind"]
        bbox = entity["bbox"]

        if kind not in CLASSES:
            raise ValueError(f"Unknown class: {kind}")

        if len(bbox) != 4 or any(type(value) is not int for value in bbox):
            raise ValueError(f"Invalid bbox: {bbox}")

        x, y, w, h = bbox

        if min(x, y) < 0 or min(w, h) <= 0:
            raise ValueError(f"Invalid bbox: {bbox}")

        if x + w > width or y + h > height:
            raise ValueError(f"Out-of-bounds bbox: {bbox}")

        key = (kind, *bbox)

        if key in boxes:
            raise ValueError(f"Duplicate annotation: {key}")

        boxes.add(key)

        is_loaded = entity.get("loaded", False)

        if type(is_loaded) is not bool:
            raise ValueError("Loaded status must be boolean")

        if is_loaded:
            if kind in ("pig", "slingshot"):
                raise ValueError(f"Invalid loaded class: {kind}")

            loaded += 1

        counts[kind] += 1

    if loaded > 1:
        raise ValueError("Multiple loaded birds")

    return counts


def validate_dataset(root, require_complete=False):
    manifest = load_manifest(root)

    totals = Counter()
    annotated = Counter()
    classes = {split: Counter() for split in SPLITS}
    levels = {}
    missing = 0
    invalid = 0

    for identity, sample in manifest["samples"].items():
        split = sample["split"]
        level = sample["level"]

        try:
            if split not in SPLITS:
                raise ValueError(f"Unknown split: {split}")

            totals[split] += 1

            if level in levels and levels[level] != split:
                raise ValueError(f"Level leakage: {level}")

            levels[level] = split

            image_path = root / sample["image"]

            with Image.open(image_path) as source:
                image = source.convert("RGB")

            if image_identity(image) != identity:
                raise ValueError("Image identity mismatch")

            if image.size != (sample["width"], sample["height"]):
                raise ValueError("Image dimensions differ")

            annotation = root / sample["annotation"]

            if not annotation.exists():
                missing += 1
                continue

            counts = validate_annotation(annotation, sample)
            classes[split].update(counts)
            annotated[split] += 1

        except (OSError, ValueError, KeyError, TypeError) as error:
            invalid += 1
            print(f"INVALID {identity[:12]}: {error}")

    print("\n========== DATASET SUMMARY ==========")
    print(f"Images: {sum(totals.values())}")
    print(f"Unique levels: {len(levels)}")
    print(f"Annotated: {sum(annotated.values())}")
    print(f"Missing annotations: {missing}")
    print(f"Invalid samples: {invalid}")

    for split in SPLITS:
        print(f"\n========== {split.upper()} ==========")
        print(f"Images: {totals[split]}")
        print(f"Annotated: {annotated[split]}")
        print(f"Levels: {sum(value == split for value in levels.values())}")

        for kind in CLASSES:
            print(f"{kind:12s}: {classes[split][kind]}")

    if invalid or (require_complete and missing):
        raise SystemExit(1)


def annotate_dataset(root, split, limit):
    import cv2
    from label_perception import label_image

    manifest = load_manifest(root)

    pending = [
        sample
        for sample in manifest["samples"].values()
        if (split is None or sample["split"] == split)
        and not (root / sample["annotation"]).exists()
    ]

    print(f"Pending annotations: {len(pending)}")
    print("1-9: Birds | P: Pig | G: Slingshot")
    print("A: Draw | L: Loaded | U: Undo | S: Save | ESC: Exit")

    try:
        for index, sample in enumerate(pending[:limit], start=1):
            print(f"\nSample {index}: {sample['level']}")
            print(sample["source"])

            if not label_image(
                root / sample["image"],
                root / sample["annotation"],
            ):
                break

    finally:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/detection/real"),
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    add = subparsers.add_parser("add")
    add.add_argument("--level", required=True)
    add.add_argument("--split", choices=SPLITS, required=True)
    add.add_argument("--images", type=Path, nargs="+", required=True)

    annotate = subparsers.add_parser("annotate")
    annotate.add_argument("--split", choices=SPLITS)
    annotate.add_argument("--limit", type=int, default=20)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--require-complete", action="store_true")

    args = parser.parse_args()

    if args.command == "add":
        add_images(args.root, args.level, args.split, args.images)

    elif args.command == "annotate":
        if args.limit <= 0:
            parser.error("--limit must be positive")

        annotate_dataset(args.root, args.split, args.limit)

    elif args.command == "validate":
        validate_dataset(args.root, args.require_complete)


if __name__ == "__main__":
    main()
