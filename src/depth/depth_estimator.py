import json
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation,
)

from config import PROCESSED_DIR, OUTPUT_DIR

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------
MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf"
INPUT_DIR = PROCESSED_DIR / "images"
OUTPUT_DIR = OUTPUT_DIR / "depth_map"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# --------------------------------------------------


class DepthEstimator:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        print(f"Loading model on {DEVICE}...")

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_name
        ).to(DEVICE)
        self.model.eval()

        print("Depth estimation model loaded!")

    def predict(self, image_path: Path, output_path: Path) -> None:
        image_path = Path(image_path)
        output_path = Path(output_path)

        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        inputs = self.processor(
            images=image,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.inference_mode():
            outputs = self.model(**inputs)

        prediction = self.processor.post_process_depth_estimation(
            outputs,
            target_sizes=[(height, width)],
        )

        depth = prediction[0]["predicted_depth"]
        depth = depth.squeeze().cpu().numpy()

        depth_min = depth.min()
        depth_max = depth.max()
        depth = (depth - depth_min) / (depth_max - depth_min + 1e-8)

        depth_image = Image.fromarray((depth * 255).astype(np.uint8))

        output_path.parent.mkdir(parents=True, exist_ok=True)
        depth_image.save(output_path)

        print(f"Depth map saved: {output_path}")

    def process_directory(
        self, input_dir: Path = INPUT_DIR, output_dir: Path = OUTPUT_DIR
    ) -> list[Path]:
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        saved: list[Path] = []
        if not input_dir.exists():
            print(f"Input directory not found: {input_dir}")
            return saved
        for image_path in sorted(input_dir.iterdir()):
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            output_path = output_dir / f"{image_path.stem}_depth.png"
            self.predict(image_path, output_path)
            saved.append(output_path)

        return saved


if __name__ == "__main__":
    estimator = DepthEstimator()
    estimator.process_directory()
