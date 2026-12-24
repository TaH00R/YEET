import json
import sys
from pathlib import Path

import torch
from PIL import Image
from test_learned_perception import serialize_predictions

from yeet.ml.center_detector import CenterDetector
from yeet.ml.detection_data import CLASSES
from yeet.ml.tiled_detector import detect_image


def main():
    torch.set_num_threads(4)

    checkpoint_path = Path(sys.argv[1])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    if checkpoint["classes"] != list(CLASSES):
        raise ValueError("Checkpoint class mismatch")

    model = CenterDetector(
        classes=len(CLASSES),
        pretrained=False,
    ).to(device)

    model.load_state_dict(checkpoint["model"])
    model.eval()

    print(
        json.dumps(
            {
                "ready": True,
                "device": str(device),
            }
        ),
        flush=True,
    )

    for line in sys.stdin:
        request = json.loads(line)

        with Image.open(request["image"]) as source:
            image = source.convert("RGB")

        result = detect_image(
            model,
            image,
            device,
            threshold=0.30,
        )

        response = {
            "entities": serialize_predictions(result),
            "tiles": result["tile_count"],
        }

        print(
            json.dumps(response),
            flush=True,
        )


if __name__ == "__main__":
    main()
