import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from yeet.ml.center_detector import (
    CenterDetector,
    detection_loss,
)
from yeet.ml.detection_data import (
    CLASSES,
    DetectionDataset,
)


def select_paths(paths, limit, seed):
    if limit <= 0 or limit >= len(paths):
        return paths

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(paths),
        generator=generator,
    )[:limit].tolist()

    return [paths[index] for index in indices]


def prepare_datasets(args):
    training = sorted((args.train / "images" / "train").glob("*.jpg"))

    validation = sorted((args.val / "images" / "train").glob("*.jpg"))

    training_identities = {path.stem for path in training}

    validation = [path for path in validation if path.stem not in training_identities]

    training = select_paths(
        training,
        args.train_limit,
        args.seed,
    )

    validation = select_paths(
        validation,
        args.val_limit,
        args.seed + 1,
    )

    return (
        DetectionDataset(args.train, training),
        DetectionDataset(args.val, validation),
    )


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None

    model.train(training)

    totals = torch.zeros(3, dtype=torch.float64)

    samples = 0
    started = perf_counter()

    for index, (images, targets) in enumerate(loader, start=1):
        images = images.to(
            device,
            non_blocking=True,
        )

        targets = tuple(target.to(device, non_blocking=True) for target in targets)

        batch = images.shape[0]

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits, geometry = model(images)

            total, classification, localization = detection_loss(
                logits, geometry, targets
            )

            if not torch.isfinite(total):
                raise RuntimeError("Nonfinite training loss")

            if training:
                total.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=10.0,
                )

                optimizer.step()

        totals += (
            torch.tensor(
                (
                    total.detach().item(),
                    classification.detach().item(),
                    localization.detach().item(),
                ),
                dtype=torch.float64,
            )
            * batch
        )

        samples += batch

        if training and index % 20 == 0:
            elapsed = perf_counter() - started

            print(
                f"Batch {index}/{len(loader)} "
                f"loss={total.item():.4f} "
                f"images/s={samples / elapsed:.2f}",
                flush=True,
            )

    means = totals / samples

    return {
        "loss": means[0].item(),
        "classification": means[1].item(),
        "localization": means[2].item(),
        "seconds": perf_counter() - started,
        "samples": samples,
    }


def train(args):
    torch.manual_seed(args.seed)

    torch.set_num_threads(min(6, os.cpu_count() or 1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    training, validation = prepare_datasets(args)

    train_loader = DataLoader(
        training,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    val_loader = DataLoader(
        validation,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = CenterDetector(
        classes=len(CLASSES),
        pretrained=not args.random_init,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    parameters = sum(parameter.numel() for parameter in model.parameters())

    model.eval()

    with torch.no_grad():
        logits, geometry = model(torch.zeros(1, 3, 384, 384, device=device))

    print("========== YEET CENTER DETECTOR ==========")
    print(f"Device: {device}")
    print(f"Parameters: {parameters:,}")
    print(f"Classes: {len(CLASSES)}")
    print(f"Training images: {len(training)}")
    print(f"Validation images: {len(validation)}")
    print(f"Classification shape: {tuple(logits.shape)}")
    print(f"Geometry shape: {tuple(geometry.shape)}")
    print(f"Batch size: {args.batch}")
    print(f"Learning rate: {args.lr}")
    print(f"Epochs: {args.epochs}")

    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output not empty: {args.output}")

    args.output.mkdir(parents=True, exist_ok=True)

    best = float("inf")
    history = []

    started = perf_counter()

    for epoch in range(1, args.epochs + 1):
        print(f"\n========== EPOCH {epoch} ==========")

        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            device,
        )

        print(f"Training loss: {train_metrics['loss']:.6f}")
        print(f"Validation loss: {val_metrics['loss']:.6f}")

        print(f"Classification loss: {val_metrics['classification']:.6f}")

        print(f"Localization loss: {val_metrics['localization']:.6f}")

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "classes": list(CLASSES),
            "stride": model.stride,
            "image_size": 384,
            "validation_loss": val_metrics["loss"],
        }

        torch.save(
            checkpoint,
            args.output / "last.pt",
        )

        if val_metrics["loss"] < best:
            best = val_metrics["loss"]

            torch.save(
                checkpoint,
                args.output / "best.pt",
            )

            print("Best checkpoint updated")

        history.append(
            {
                "epoch": epoch,
                "train": train_metrics,
                "validation": val_metrics,
            }
        )

        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")

    elapsed = perf_counter() - started

    print("\n========== TRAINING SUMMARY ==========")
    print(f"Epochs: {args.epochs}")
    print(f"Parameters: {parameters:,}")
    print(f"Best validation loss: {best:.6f}")
    print(f"Total training time: {elapsed:.3f}s")
    print(f"Checkpoint: {args.output / 'best.pt'}")
    print("Real evaluation: NOT RUN")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        type=Path,
        default=Path("data/detection/exports/train_v1"),
    )

    parser.add_argument(
        "--val",
        type=Path,
        default=Path("data/detection/exports/pilot"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/center_detector/day10_smoke"),
    )

    parser.add_argument("--train-limit", type=int, default=1024)
    parser.add_argument("--val-limit", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--random-init", action="store_true")

    args = parser.parse_args()

    if min(args.epochs, args.batch) <= 0 or args.workers < 0:
        parser.error("Invalid training configuration")

    train(args)


if __name__ == "__main__":
    main()
