import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

from detection_dataset import image_identity
from PIL import Image


def crop_candidate(image, bbox):
    x, y, w, h = map(int, bbox)

    if min(w, h) < 5:
        return None

    padding = max(3, round(max(w, h) * 0.15))

    x0 = max(0, x - padding)
    y0 = max(0, y - padding)

    x1 = min(image.width, x + w + padding)
    y1 = min(image.height, y + h + padding)

    if x1 <= x0 or y1 <= y0:
        return None

    return image.crop((x0, y0, x1, y1))


def classify_pool(observations):
    positive_classes = {
        observation["kind"]
        for observation in observations
        if observation["status"] == "confirmed"
    }

    other_evidence = any(
        observation["status"] != "confirmed" for observation in observations
    )

    if len(positive_classes) > 1:
        return "conflicting"

    if positive_classes and other_evidence:
        return "mixed_evidence"

    if positive_classes:
        return "provisional_positive"

    if any(observation["status"] == "uncertain" for observation in observations):
        return "uncertain"

    return "rejected_candidate"


def mine_examples(source, output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output not empty: {output}")

    crop_dir = output / "crops"
    crop_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line) for line in source.read_text().splitlines() if line.strip()
    ]

    examples = {}
    original_counts = Counter()

    skipped = 0
    duplicates = 0

    start = perf_counter()

    for record in records:
        if record["split"] in ("val", "test"):
            continue

        with Image.open(record["source"]) as source_image:
            image = source_image.convert("RGB")

        if image_identity(image) != record["identity"]:
            raise ValueError(f"Source frame changed: {record['source']}")

        for status in ("confirmed", "uncertain", "rejected"):
            for entity in record[status]:
                original_counts[status] += 1

                crop = crop_candidate(image, entity["bbox"])

                if crop is None:
                    skipped += 1
                    continue

                identity = image_identity(crop)

                observation = {
                    "frame": record["identity"],
                    "source": record["source"],
                    "split": record["split"],
                    "level": record["level"],
                    "status": status,
                    "kind": entity["kind"],
                    "bbox": entity["bbox"],
                    "score": entity.get(
                        "score",
                        entity.get("best_score"),
                    ),
                    "best_kind": entity.get("best_kind"),
                    "reason": entity.get("reason"),
                }

                if identity in examples:
                    examples[identity]["observations"].append(observation)

                    duplicates += 1
                    continue

                destination = crop_dir / f"{identity}.png"
                crop.save(destination)

                examples[identity] = {
                    "identity": identity,
                    "image": f"crops/{identity}.png",
                    "width": crop.width,
                    "height": crop.height,
                    "observations": [observation],
                }

    pools = Counter()
    positive_classes = Counter()
    rejection_reasons = Counter()
    split_counts = Counter()

    destination = output / "manifest.jsonl"

    with destination.open("w") as stream:
        for example in examples.values():
            observations = example["observations"]

            pool = classify_pool(observations)

            observed_splits = {item["split"] for item in observations}

            split = "train" if observed_splits == {"train"} else "unassigned"

            example["pool"] = pool
            example["split"] = split
            example["verified_ground_truth"] = False

            example["safe_as_negative"] = False

            pools[pool] += 1
            split_counts[split] += 1

            if pool == "provisional_positive":
                positive_classes[observations[0]["kind"]] += 1

            for observation in observations:
                if observation["status"] == "rejected":
                    rejection_reasons[observation["reason"]] += 1

            stream.write(json.dumps(example) + "\n")

    elapsed = perf_counter() - start

    report = {
        "source_frames": len(records),
        "original_candidates": dict(original_counts),
        "unique_patches": len(examples),
        "duplicate_patches": duplicates,
        "skipped": skipped,
        "pools": dict(pools),
        "splits": dict(split_counts),
        "provisional_classes": dict(positive_classes),
        "rejection_reasons": dict(rejection_reasons),
        "elapsed_seconds": elapsed,
    }

    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    print("========== EXAMPLE MINING ==========")
    print(f"Source frames: {len(records)}")
    print(f"Original candidates: {sum(original_counts.values())}")
    print(f"Unique patches: {len(examples)}")
    print(f"Duplicate patches: {duplicates}")
    print(f"Skipped: {skipped}")
    print(f"Elapsed: {elapsed:.3f}s")

    print("\n========== EXAMPLE POOLS ==========")

    for pool, count in pools.most_common():
        print(f"{pool:24s}: {count}")

    print("\n========== SPLITS ==========")

    for split, count in split_counts.items():
        print(f"{split:24s}: {count}")

    print("\n========== POSITIVE CLASSES ==========")

    for kind, count in positive_classes.most_common():
        print(f"{kind:24s}: {count}")

    print("\n========== REJECTION REASONS ==========")

    for reason, count in rejection_reasons.most_common():
        print(f"{reason!s:28s}: {count}")

    print(f"\nOutput: {output}")
    print("Automatically assigned negative labels: 0")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/detection/pseudo/teacher_v1/manifest.jsonl"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/detection/mined/v1"),
    )

    args = parser.parse_args()

    mine_examples(args.input, args.output)


if __name__ == "__main__":
    main()
