import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import INPUT_DIR, PROCESSED_DIR

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SUPPORTED_FORMATS = {"JPEG", "PNG"}
MAX_IMAGE_SIZE = 1600
BLUR_THRESHOLD = 100.0


def validate_image(image_path):
    """Validate extension, actual format and image integrity.

    Returns the actual image format string (e.g. "JPEG", "PNG").
    Raises ValueError for unsupported extensions, unsupported formats,
    or corrupted/unreadable files.
    """
    image_path = Path(image_path)
    if image_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported extension: {image_path.suffix}")
    try:
        with Image.open(image_path) as img:
            actual_format = img.format
            img.verify()
        if actual_format not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported image format: {actual_format}")
        return actual_format
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError(f"Invalid or corrupted image: {image_path}") from error


def extract_metadata(image):
    """Extract original dimensions and EXIF information.

    Returns a dict with original_size, focal_length_mm, and focal_length_35mm.
    Focal length fields are optional and None when not present in EXIF.
    """
    metadata = {
        "original_size": list(image.size),
        "focal_length_mm": None,
        "focal_length_35mm": None,
    }
    exif = image.getexif()
    focal_length = exif.get(37386)
    if focal_length is not None:
        metadata["focal_length_mm"] = float(focal_length)
    focal_length_35mm = exif.get(41729)
    if focal_length_35mm is not None:
        metadata["focal_length_35mm"] = float(focal_length_35mm)
    return metadata


def correct_orientation(image):
    """Apply EXIF rotation (transpose) to the image.

    Returns the orientation-corrected image. The original image object is
    not modified.
    """
    return ImageOps.exif_transpose(image)


def resize_image(image):
    """Limit the longest dimension to MAX_IMAGE_SIZE pixels.

    Returns a tuple of (resized_image, scale_factor). The scale factor is
    calculated relative to the original dimensions. Images already within
    the limit are returned unchanged with scale 1.0.
    """
    width, height = image.size
    longest = max(width, height)
    if longest <= MAX_IMAGE_SIZE:
        return image, 1.0
    scale = MAX_IMAGE_SIZE / longest
    new_size = (int(round(width * scale)), int(round(height * scale)))
    resized = image.resize(new_size, Image.LANCZOS)
    return resized, scale


def check_sharpness(image):
    """Detect potentially blurry images using Laplacian variance.

    Returns a tuple of (blur_score, is_blurry). A lower variance indicates
    a blurrier image. The BLUR_THRESHOLD is an initial heuristic.
    """
    gray = np.array(image.convert("L"))
    score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return score, score < BLUR_THRESHOLD


def process_directory(input_dir, output_dir):
    """Process all supported photographs in input_dir.

    Original photographs are never modified. For each image the pipeline is:
    validate -> extract metadata -> correct orientation -> resize -> check
    sharpness -> save processed PNG -> record in meta.json.

    Both successful and failed images are recorded in the metadata file.
    Returns a list of result dicts.
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    images_dir = output_dir / "images"
    metadata_dir = output_dir / "metadata"
    images_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for path in sorted(input_dir.iterdir()):
        if not path.is_file():
            continue
        result = {
            "source": str(path),
            "filename": path.name,
            "success": False,
        }
        try:
            actual_format = validate_image(path)
            with Image.open(path) as image:
                image.load()
                meta = extract_metadata(image)
                corrected = correct_orientation(image).convert("RGB")
                resized, scale = resize_image(corrected)
                blur_score, is_blurry = check_sharpness(resized)

            output_path = images_dir / f"{path.stem}.png"
            resized.save(output_path, format="PNG")

            result.update(
                {
                    "success": True,
                    "format": actual_format,
                    "original_size": meta["original_size"],
                    "focal_length_mm": meta["focal_length_mm"],
                    "focal_length_35mm": meta["focal_length_35mm"],
                    "resize_scale": scale,
                    "size_after": list(resized.size),
                    "blur_score": blur_score,
                    "is_blurry": is_blurry,
                    "output_path": str(output_path),
                    "processed_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        except (ValueError, OSError, UnidentifiedImageError) as error:
            result["error"] = str(error)
        except Exception as error:  # noqa: BLE001
            warnings.warn(f"Unexpected error processing {path}: {error}")
            result["error"] = f"Unexpected error: {error}"

        results.append(result)

    metadata_path = metadata_dir / "meta.json"
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    return results


def main():
    process_directory(INPUT_DIR, PROCESSED_DIR)


if __name__ == "__main__":
    main()
