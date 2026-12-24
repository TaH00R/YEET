import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from adapt_center_detector import (
    AdaptationDataset,
    read_real_frames,
)
from PIL import Image
from torch.utils.data import DataLoader
from train_center_detector import run_epoch

from yeet.ml.center_detector import CenterDetector
from yeet.ml.detection_data import CLASSES


class MixedDataset(AdaptationDataset):
    def __getitem__(self, index):
        image, heatmap, geometry, mask = super().__getitem__(index)

        return image, (heatmap, geometry, mask)


def load_real_annotations(directory):
    records = []
    coverage = Counter()
    seen = set()

    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text())
        source = Path(payload["image"]).resolve()

        if source in seen:
            raise ValueError(f"Duplicate image: {source}")

        seen.add(source)

        with Image.open(source) as original:
            image = original.convert("RGB")

        if image.size != (payload["width"], payload["height"]):
            raise ValueError(f"Invalid dimensions: {source}")

        annotations = []

        for entity in payload["entities"]:
            kind = entity["kind"]

            if kind not in CLASSES:
                continue

            x, y, w, h = map(float, entity["bbox"])

            if (
                min(x, y) < 0
                or min(w, h) <= 0
                or x + w > image.width
                or y + h > image.height
            ):
                raise ValueError(f"Invalid bounding box: {source}")

            annotations.append((CLASSES.index(kind), x, y, w, h))

            coverage[kind] += 1

        if not annotations:
            raise ValueError(f"Missing annotations: {source}")

        records.append(
            {
                "source": str(source),
                "image": image,
                "annotations": annotations,
                "hard_examples": [],
            }
        )

    if not records:
        raise ValueError("No real annotations found")

    return records, coverage


def train(args):
    if not args.reviewed:
        raise ValueError("Review the annotations before training")

    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    original, development = read_real_frames(
        args.predictions,
        args.teacher,
    )

    new_frames, coverage = load_real_annotations(args.annotations)

    reserved = {row["source"] for row in development}

    new_sources = {row["source"] for row in new_frames}

    original_sources = {row["source"] for row in original}

    if new_sources & (reserved | original_sources):
        raise ValueError("Duplicate or reserved training sources")

    training = original + new_frames * 4

    dataset = MixedDataset(
        args.synthetic,
        training,
        args.synthetic_count,
        args.real_count,
        args.seed,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
    )

    if tuple(checkpoint["classes"]) != tuple(CLASSES):
        raise ValueError("Checkpoint class order mismatch")

    model = CenterDetector(
        classes=len(CLASSES),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["model"])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(args.output)

    args.output.mkdir(parents=True, exist_ok=True)

    print("========== REAL ADAPTATION V2 ==========")
    print(f"Device: {device}")
    print(f"Original training frames: {len(original)}")
    print(f"New training frames: {len(new_frames)}")
    print(f"Reserved development frames: {len(development)}")
    print(f"Synthetic samples/epoch: {args.synthetic_count}")
    print(f"Real samples/epoch: {args.real_count}")
    print(f"Learning rate: {args.lr}")

    print("\n========== NEW CLASS COVERAGE ==========")

    for kind, count in coverage.most_common():
        print(f"{kind:12s}: {count}")

    history = []

    for epoch in range(1, args.epochs + 1):
        dataset.epoch = epoch

        print(f"\n========== EPOCH {epoch} ==========")

        metrics = run_epoch(
            model,
            loader,
            device,
            optimizer,
        )

        history.append(
            {
                "epoch": epoch,
                **metrics,
            }
        )

        print(f"Loss: {metrics['loss']:.6f}")
        print(f"Classification: {metrics['classification']:.6f}")
        print(f"Localization: {metrics['localization']:.6f}")
        print(f"Elapsed: {metrics['seconds']:.2f}s")

        torch.save(
            {
                **checkpoint,
                "epoch": checkpoint["epoch"] + epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "validation_loss": None,
                "adaptation_metrics": metrics,
            },
            args.output / "adapted.pt",
        )

        report = {
            "history": history,
            "original_sources": sorted(original_sources),
            "new_sources": sorted(new_sources),
            "development_sources": sorted(reserved),
            "new_class_coverage": dict(coverage),
            "independent_accuracy_verified": False,
        }

        (args.output / "adaptation.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

    print("\n========== COMPLETE ==========")
    print(f"Checkpoint: {args.output / 'adapted.pt'}")
    print("Independent evaluation: PENDING")
    print("Execution policy: SHADOW ONLY")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/detection/real_v2/annotations"),
    )

    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/detection/inference/full_v1/predictions.json"),
    )

    parser.add_argument(
        "--teacher",
        type=Path,
        default=Path("data/detection/pseudo/teacher_v1/manifest.jsonl"),
    )

    parser.add_argument(
        "--synthetic",
        type=Path,
        default=Path("data/detection/exports/train_v1"),
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("models/center_detector/day10_adapted_v1/adapted.pt"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/center_detector/day12_adapted_v2"),
    )

    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--synthetic-count", type=int, default=1024)
    parser.add_argument("--real-count", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reviewed", action="store_true")

    train(parser.parse_args())


if __name__ == "__main__":
    main()
