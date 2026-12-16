import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from yeet.vision.digits import DigitRecognizer
from yeet.vision.glyph_similarity import aligned_similarity


def load_glyph(path):
    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE,
    )

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    return image


def save_image(path, image):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Cannot save {path}")


def cluster_unknown(samples, threshold):
    clusters = []

    for sample in samples:
        best_index = None
        best_similarity = threshold

        for index, cluster in enumerate(clusters):
            similarity = min(
                aligned_similarity(
                    sample["image"],
                    member["image"],
                )
                for member in cluster
            )

            if similarity >= best_similarity:
                best_similarity = similarity
                best_index = index

        if best_index is None:
            clusters.append([sample])
        else:
            clusters[best_index].append(sample)

    clusters.sort(
        key=len,
        reverse=True,
    )

    return clusters


def representative(cluster):
    if len(cluster) == 1:
        return cluster[0]

    scores = []

    for sample in cluster:
        score = np.mean(
            [
                aligned_similarity(
                    sample["image"],
                    other["image"],
                )
                for other in cluster
            ]
        )

        scores.append(float(score))

    return cluster[int(np.argmax(scores))]


def make_contact_sheet(clusters, output):
    width = 800
    row_height = 110

    sheet = Image.new(
        "RGB",
        (
            width,
            max(row_height, len(clusters) * row_height),
        ),
        "#151515",
    )

    draw = ImageDraw.Draw(sheet)

    for index, cluster in enumerate(clusters):
        y = index * row_height

        draw.text(
            (10, y + 10),
            f"Cluster {index:03d}",
            fill="white",
        )

        draw.text(
            (10, y + 30),
            f"Samples: {len(cluster)}",
            fill="white",
        )

        medoid = representative(cluster)

        samples = [
            medoid,
            *[sample for sample in cluster if sample is not medoid][:7],
        ]

        for column, sample in enumerate(samples):
            image = Image.fromarray(sample["image"]).convert("RGB")

            image = image.resize(
                (48, 72),
                Image.Resampling.NEAREST,
            )

            x = 150 + column * 75

            sheet.paste(
                image,
                (x, y + 5),
            )

            draw.text(
                (x, y + 80),
                "rep" if column == 0 else str(column),
                fill="white",
            )

    sheet.save(output)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--harvest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--templates",
        type=Path,
        default=Path("data/calibration/score_digits/train"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.85,
    )

    args = parser.parse_args()

    if args.output.exists():
        parser.error("Output directory already exists")

    if not 0 < args.threshold <= 1:
        parser.error("Invalid clustering threshold")

    recognizer = DigitRecognizer.from_directory(args.templates)

    manifest = json.loads((args.harvest / "manifest.json").read_text())

    args.output.mkdir(parents=True)

    recognized = Counter()
    unknown = []
    records = []
    index = 0

    print("========== TEMPLATE BANK ==========")
    print(f"Classes: {len(recognizer.templates)}")
    print(f"Missing: {recognizer.missing_digits}")

    for sample in manifest["samples"]:
        for relative in sample["glyphs"]:
            image = load_glyph(args.harvest / relative)

            result = recognizer.recognize(image)

            record = {
                "index": index,
                "source": relative,
                "digit": result.digit,
                "candidate": result.candidate,
                "similarity": result.similarity,
                "margin": result.margin,
                "reason": result.reason,
            }

            records.append(record)

            if result.valid:
                recognized[result.digit] += 1

                save_image(
                    args.output / "recognized" / str(result.digit) / f"{index:04d}.png",
                    image,
                )

            else:
                unknown.append(
                    {
                        **record,
                        "image": image,
                    }
                )

            index += 1

    clusters = cluster_unknown(
        unknown,
        args.threshold,
    )

    cluster_records = []

    print("\n========== RECOGNIZED ==========")

    for digit in range(10):
        print(f"Digit {digit}: {recognized[digit]:3d}")

    print("\n========== UNKNOWN CLUSTERS ==========")

    for cluster_index, cluster in enumerate(clusters):
        name = f"cluster_{cluster_index:03d}"

        directory = args.output / "unknown" / name

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        medoid = representative(cluster)

        save_image(
            directory / "representative.png",
            medoid["image"],
        )

        members = []

        for sample in cluster:
            filename = f"{sample['index']:04d}.png"

            save_image(
                directory / filename,
                sample["image"],
            )

            members.append(
                {key: value for key, value in sample.items() if key != "image"}
            )

        cluster_records.append(
            {
                "cluster": name,
                "size": len(cluster),
                "representative": medoid["index"],
                "members": members,
                "label": None,
            }
        )

        print(
            f"{name} | "
            f"Samples: {len(cluster):3d} | "
            f"Nearest known: {medoid['candidate']} | "
            f"Similarity: {medoid['similarity']:.4f}"
        )

    make_contact_sheet(
        clusters,
        args.output / "contact_sheet.png",
    )

    report = {
        "schema_version": 1,
        "total": index,
        "recognized": sum(recognized.values()),
        "unknown": len(unknown),
        "distribution": dict(recognized),
        "records": records,
        "clusters": cluster_records,
    }

    (args.output / "manifest.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== SUMMARY ==========")
    print(f"Total glyphs: {index}")
    print(f"Recognized: {sum(recognized.values())}")
    print(f"Unknown: {len(unknown)}")
    print(f"Unknown clusters: {len(clusters)}")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
