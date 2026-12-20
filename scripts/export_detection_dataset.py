import argparse
import json
import shutil
from collections import Counter
from math import isfinite
from pathlib import Path
from time import perf_counter

from detection_dataset import (
    CLASSES,
    image_identity,
    validate_annotation,
)
from PIL import Image


def normalized_box(bbox, width, height):
    x, y, w, h = bbox

    return (
        (x + w / 2) / width,
        (y + h / 2) / height,
        w / width,
        h / height,
    )


def annotation_signature(entities):
    return tuple(sorted((entity["kind"], *entity["bbox"]) for entity in entities))


def prepare_sample(root, sample, size):
    if sample["split"] != "train":
        raise ValueError("Synthetic sample outside training split")

    image_path = root / sample["image"]
    annotation_path = root / sample["annotation"]

    with Image.open(image_path) as source:
        image = source.convert("RGB")
        identity = image_identity(image)
        width, height = image.size

    if (width, height) != (size, size):
        raise ValueError(f"Invalid image dimensions: {image_path}")

    metadata = {
        "width": width,
        "height": height,
    }

    validate_annotation(annotation_path, metadata)

    annotation = json.loads(annotation_path.read_text())
    entities = annotation["entities"]

    labels = []

    for entity in entities:
        visibility = entity["visibility"]

        if not isfinite(visibility) or not 0.45 <= visibility <= 1:
            raise ValueError(f"Invalid visibility: {annotation_path}")

        class_id = CLASSES.index(entity["kind"])

        box = normalized_box(
            entity["bbox"],
            width,
            height,
        )

        labels.append(f"{class_id} " + " ".join(f"{value:.8f}" for value in box))

    return {
        "identity": identity,
        "signature": annotation_signature(entities),
        "image": image_path,
        "entities": entities,
        "labels": "\n".join(labels) + ("\n" if labels else ""),
    }


def export_dataset(root, output):
    configuration = json.loads((root / "config.json").read_text())

    if configuration["classes"] != list(CLASSES):
        raise ValueError("Class order mismatch")

    samples = [
        json.loads(line)
        for line in (root / "manifest.jsonl").read_text().splitlines()
        if line.strip()
    ]

    if len(samples) != configuration["count"]:
        raise ValueError("Manifest sample count mismatch")

    seen = {}
    accepted = []

    duplicates = 0
    negatives = 0
    occluded = 0

    counts = Counter()
    start = perf_counter()

    for sample in samples:
        prepared = prepare_sample(
            root,
            sample,
            configuration["size"],
        )

        identity = prepared["identity"]
        signature = prepared["signature"]

        if identity in seen:
            if seen[identity] != signature:
                raise ValueError(f"Conflicting annotations: {prepared['image']}")

            duplicates += 1
            continue

        seen[identity] = signature
        accepted.append(prepared)

        if not prepared["entities"]:
            negatives += 1

        for entity in prepared["entities"]:
            counts[entity["kind"]] += 1

            if entity["visibility"] < 0.95:
                occluded += 1

    missing = [kind for kind in CLASSES if kind != "slingshot" and counts[kind] == 0]

    if missing:
        raise ValueError(f"Missing synthetic classes: {missing}")

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Export directory is not empty: {output}")

    image_dir = output / "images" / "train"
    label_dir = output / "labels" / "train"

    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for sample in accepted:
        identity = sample["identity"]

        image_path = image_dir / f"{identity}.jpg"
        label_path = label_dir / f"{identity}.txt"

        shutil.copy2(sample["image"], image_path)
        label_path.write_text(sample["labels"])

    total_entities = sum(counts.values())
    elapsed = perf_counter() - start

    report = {
        "source": str(root),
        "classes": list(CLASSES),
        "input_images": len(samples),
        "exported_images": len(accepted),
        "duplicates_removed": duplicates,
        "negative_images": negatives,
        "annotations": total_entities,
        "occluded_entities": occluded,
        "class_counts": dict(counts),
        "elapsed_seconds": elapsed,
        "held_out_evaluation_ready": False,
    }

    (output / "dataset.json").write_text(json.dumps(report, indent=2) + "\n")

    print("========== DATASET VALIDATION ==========")
    print(f"Input images: {len(samples)}")
    print(f"Valid unique images: {len(accepted)}")
    print(f"Duplicates removed: {duplicates}")
    print("Conflicting annotations: 0")
    print(f"Negative images: {negatives}")
    print(f"Annotations: {total_entities}")
    print(f"Occluded entities: {occluded}")
    print(f"Elapsed: {elapsed:.3f}s")

    print("\n========== CLASS COVERAGE ==========")

    for kind in CLASSES:
        print(f"{kind:12s}: {counts[kind]}")

    print("\n========== EXPORT ==========")
    print(f"Images: {image_dir}")
    print(f"Labels: {label_dir}")
    print("Status: PASS")
    print("Held-out evaluation: NOT READY")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/detection/synthetic/pilot"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/exports/pilot"),
    )

    args = parser.parse_args()

    export_dataset(args.input, args.output)


if __name__ == "__main__":
    main()
