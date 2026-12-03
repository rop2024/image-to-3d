import torch
import numpy as np

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForDepthEstimation
)

MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class DepthEstimator:

    def __init__(self):
        print(f"Loading model on {DEVICE}...")

        self.processor = AutoImageProcessor.from_pretrained(
            MODEL_NAME
        )

        self.model = AutoModelForDepthEstimation.from_pretrained(
            MODEL_NAME
        ).to(DEVICE)

        self.model.eval()

        print("Depth estimation model loaded!")

    def predict(self, image_path, output_path):

        image = Image.open(image_path).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():
            outputs = self.model(**inputs)

        prediction = self.processor.post_process_depth_estimation(
            outputs,
            target_sizes=[(image.height, image.width)]
        )

        depth = prediction[0]["predicted_depth"]

        depth = depth.squeeze().cpu().numpy()

        depth_min = depth.min()
        depth_max = depth.max()

        depth = (depth - depth_min) / (depth_max - depth_min + 1e-8)

        depth_image = Image.fromarray(
            (depth * 255).astype(np.uint8)
        )

        depth_image.save(output_path)

        print(f"Depth map saved: {output_path}")


if __name__ == "__main__":

    estimator = DepthEstimator()

    estimator.predict(
        "data/input/room.jpg",
        "outputs/depth_maps/room_depth.png"
    )