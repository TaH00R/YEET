import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.functional import normalize, to_tensor

from yeet.ml.center_detector import (
    CenterDetector,
    geometry_loss,
    heatmap_loss,
)
from yeet.ml.detection_data import encode_targets

SIZE = 384
STRIDE = 4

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
)

FIRST_SCENE = (1, 2, 4, 5, 7, 17, 18, 19, 20)
SECOND_SCENE = (3, 6, 8)
VALIDATION_SCENE = tuple(range(9, 17))

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def box(kind, x, y, width=26, height=26):
    return (
        CLASSES.index(kind),
        x - width / 2,
        y - height / 2,
        width,
        height,
    )


def reference_annotations(index):
    if index in FIRST_SCENE:
        queue_y = 816 if index == 17 else 829

        return [
            box("red", 510, 742, 24, 26),
            box("red", 653, queue_y),
            box("red", 691, 829),
            box("pig", 1148, 679),
        ]

    if index in SECOND_SCENE:
        queue = {
            3: [(457, 794), (481, 783), (503, 795)],
            6: [(457, 794), (481, 794), (503, 783)],
            8: [(457, 794), (481, 794), (503, 794)],
        }[index]

        return [
            box("red", 528, 714, 24, 26),
            box("red", 422, 829),
            *(box("red", x, y) for x, y in queue),
            box("pig", 1087, 719),
            box("pig", 1159, 719),
            box("pig", 1235, 719),
            box("pig", 1351, 678),
        ]

    if index in VALIDATION_SCENE:
        queue_y = 841 if index == 11 else 852

        return [
            box("red", 484, 772, 23, 26),
            box("red", 383, 852, 23, 24),
            box("red", 412, queue_y, 23, 24),
            box("red", 442, 852, 23, 24),
            box("pig", 1324, 852, 25, 25),
            box("pig", 1354, 852, 25, 25),
        ]

    raise ValueError(f"Unknown reference frame: {index}")


def overlaps(first, second):
    x, y, w, h = first
    a, b, c, d = second

    return x < a + c and x + w > a and y < b + d and y + h > b


def read_real_frames(predictions, teacher_path):
    payload = json.loads(predictions.read_text())

    if isinstance(payload, dict):
        payload = payload.get("frames", payload.get("predictions"))

    if not isinstance(payload, list) or len(payload) != 20:
        raise ValueError("Expected the original 20-frame replay")

    splits = {}

    if teacher_path.exists():
        for line in teacher_path.read_text().splitlines():
            row = json.loads(line)
            source = str(Path(row["source"]).resolve())
            splits[source] = row.get("split", "unassigned")

    training = []
    validation = []

    for index, row in enumerate(payload, 1):
        source = Path(row["source"]).resolve()

        with Image.open(source) as image:
            image = image.convert("RGB")

        expected = (1920, 1080) if index in VALIDATION_SCENE else (1840, 1053)

        if image.size != expected:
            raise ValueError(f"Unexpected frame size at {index}: {image.size}")

        annotations = reference_annotations(index)

        for _, x, y, w, h in annotations:
            if x < 0 or y < 0 or x + w > image.width or y + h > image.height:
                raise ValueError("Reference box outside image")

        hard_examples = []

        for entity in row["entities"]:
            bbox = tuple(entity["bbox"])

            if not any(overlaps(bbox, annotation[1:]) for annotation in annotations):
                hard_examples.append(bbox)

        record = {
            "source": str(source),
            "image": image,
            "annotations": annotations,
            "hard_examples": hard_examples,
        }

        if index in VALIDATION_SCENE:
            validation.append(record)
        else:
            split = splits.get(str(source), "unassigned")

            if split not in ("train", "unassigned"):
                raise ValueError(f"Refusing to train on {split} image: {source}")

            training.append(record)

    return training, validation


def crop_labels(annotations, left, top):
    labels = []

    for class_id, x, y, w, h in annotations:
        if not overlaps(
            (x, y, w, h),
            (left, top, SIZE, SIZE),
        ):
            continue

        if x < left or y < top or x + w > left + SIZE or y + h > top + SIZE:
            return None

        labels.append(
            (
                class_id,
                (x - left + w / 2) / SIZE,
                (y - top + h / 2) / SIZE,
                w / SIZE,
                h / SIZE,
            )
        )

    return labels


def real_crop(record, rng):
    image = record["image"]
    annotations = record["annotations"]
    hard_examples = record["hard_examples"]

    for _ in range(64):
        mode = rng.random()

        if mode < 0.45 and hard_examples:
            x, y, w, h = hard_examples[int(rng.integers(len(hard_examples)))]
        elif mode < 0.85:
            _, x, y, w, h = annotations[int(rng.integers(len(annotations)))]
        else:
            x = rng.uniform(0, image.width)
            y = rng.uniform(0, image.height)
            w = h = 0

        left = int(x + w / 2 - SIZE / 2)
        top = int(y + h / 2 - SIZE / 2)

        left += int(rng.integers(-100, 101))
        top += int(rng.integers(-100, 101))

        left = int(np.clip(left, 0, image.width - SIZE))
        top = int(np.clip(top, 0, image.height - SIZE))

        labels = crop_labels(annotations, left, top)

        if labels is not None:
            patch = image.crop((left, top, left + SIZE, top + SIZE))

            return patch, labels

    raise RuntimeError("Could not obtain a valid real crop")


class AdaptationDataset(Dataset):
    def __init__(
        self,
        synthetic_root,
        real_frames,
        synthetic_count,
        real_count,
        seed,
    ):
        self.synthetic_root = synthetic_root
        self.real_frames = real_frames
        self.synthetic_count = synthetic_count
        self.real_count = real_count
        self.seed = seed
        self.epoch = 0

        self.paths = sorted((synthetic_root / "images/train").glob("*"))

        if not self.paths:
            raise ValueError("Synthetic replay dataset is empty")

    def __len__(self):
        return self.synthetic_count + self.real_count

    def synthetic_sample(self, rng):
        path = self.paths[int(rng.integers(len(self.paths)))]

        label_path = self.synthetic_root / "labels/train" / f"{path.stem}.txt"

        labels = []

        for line in label_path.read_text().splitlines():
            class_id, x, y, w, h = line.split()

            labels.append(
                (
                    int(class_id),
                    float(x),
                    float(y),
                    float(w),
                    float(h),
                )
            )

        with Image.open(path) as image:
            image = image.convert("RGB").resize(
                (SIZE, SIZE),
                Image.Resampling.BILINEAR,
            )

        return image, labels

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)

        if index < self.synthetic_count:
            image, labels = self.synthetic_sample(rng)
        else:
            record = self.real_frames[int(rng.integers(len(self.real_frames)))]
            image, labels = real_crop(record, rng)

        tensor = normalize(to_tensor(image), MEAN, STD)

        heatmap, geometry, mask = encode_targets(
            labels,
            size=SIZE,
            stride=STRIDE,
        )

        return (
            tensor,
            torch.as_tensor(heatmap),
            torch.as_tensor(geometry),
            torch.as_tensor(mask),
        )


def train(args):
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training, validation = read_real_frames(
        args.predictions,
        args.teacher,
    )

    dataset = AdaptationDataset(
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
        num_workers=2,
        pin_memory=device.type == "cuda",
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
    )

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

    args.output.mkdir(parents=True, exist_ok=True)

    history = []

    print("========== REAL DOMAIN ADAPTATION ==========")
    print(f"Device: {device}")
    print(f"Training frames: {len(training)}")
    print(f"Reserved development frames: {len(validation)}")
    print(f"Synthetic samples per epoch: {args.synthetic_count}")
    print(f"Real samples per epoch: {args.real_count}")
    print(f"Training samples per epoch: {len(dataset)}")
    print(f"Learning rate: {args.lr}")

    for epoch in range(1, args.epochs + 1):
        dataset.epoch = epoch
        model.train()

        total_loss = 0.0
        total_classification = 0.0
        total_localization = 0.0

        for images, heatmaps, geometry, mask in loader:
            images = images.to(device)
            heatmaps = heatmaps.to(device)
            geometry = geometry.to(device)
            mask = mask.to(device)

            optimizer.zero_grad(set_to_none=True)

            logits, predicted_geometry = model(images)

            classification = heatmap_loss(logits, heatmaps)

            localization = geometry_loss(
                predicted_geometry,
                geometry,
                mask,
            )

            loss = classification + 2 * localization

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite adaptation loss")

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=10.0,
            )

            optimizer.step()

            total_loss += loss.item()
            total_classification += classification.item()
            total_localization += localization.item()

        metrics = {
            "epoch": epoch,
            "loss": total_loss / len(loader),
            "classification": total_classification / len(loader),
            "localization": total_localization / len(loader),
        }

        history.append(metrics)

        print(f"\n========== EPOCH {epoch} ==========")
        print(f"Loss: {metrics['loss']:.6f}")
        print(f"Classification: {metrics['classification']:.6f}")
        print(f"Localization: {metrics['localization']:.6f}")

        torch.save(
            {
                **checkpoint,
                "epoch": checkpoint["epoch"] + epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "adaptation_metrics": metrics,
                "validation_loss": None,
            },
            args.output / "adapted.pt",
        )

    report = {
        "history": history,
        "training_sources": [row["source"] for row in training],
        "development_sources": [row["source"] for row in validation],
        "annotation_quality": "visually_estimated",
        "independent_test": False,
    }

    (args.output / "adaptation.json").write_text(json.dumps(report, indent=2))

    print("\n========== ADAPTATION COMPLETE ==========")
    print(f"Checkpoint: {args.output / 'adapted.pt'}")
    print("Real evaluation: NOT RUN")
    print("Production promotion: NOT AUTHORIZED")


def main():
    parser = argparse.ArgumentParser()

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
        default=Path("models/center_detector/day10_full_v1/best.pt"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/center_detector/day10_adapted_v1"),
    )

    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--synthetic-count", type=int, default=2048)
    parser.add_argument("--real-count", type=int, default=768)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=42)

    train(parser.parse_args())


if __name__ == "__main__":
    main()
