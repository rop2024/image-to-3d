import json
from pathlib import Path

import numpy as np
from PIL import Image

from config import INPUT_DIR, OUTPUT_DIR, PROCESSED_DIR, PROJECT_ROOT
from src.preprocessing import image_processor
from src.preprocessing.image_processor import (
    BLUR_THRESHOLD,
    MAX_IMAGE_SIZE,
    check_sharpness,
    correct_orientation,
    extract_metadata,
    process_directory,
    resize_image,
    validate_image,
)


def _make_image(path: Path, size: tuple[int, int], blurry: bool = False) -> None:
    if blurry:
        data = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        data[:] = 128
    else:
        data = np.random.randint(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(data).save(path)


def test_validate_supported_extensions(tmp_path: Path) -> None:
    for name in ["a.jpg", "b.jpeg", "c.png"]:
        _make_image(tmp_path / name, (100, 100))
        fmt = validate_image(tmp_path / name)
        assert fmt in {"JPEG", "PNG"}


def test_validate_unsupported_extension(tmp_path: Path) -> None:
    _make_image(tmp_path / "a.bmp", (100, 100))
    try:
        validate_image(tmp_path / "a.bmp")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_validate_unreadable_file(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"not a real png")
    try:
        validate_image(tmp_path / "a.png")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_extract_metadata(tmp_path: Path) -> None:
    _make_image(tmp_path / "a.jpg", (300, 200))
    with Image.open(tmp_path / "a.jpg") as image:
        meta = extract_metadata(image)
    assert meta["original_size"] == [300, 200]
    assert meta["focal_length_mm"] is None
    assert meta["focal_length_35mm"] is None


def test_correct_orientation(tmp_path: Path) -> None:
    _make_image(tmp_path / "a.jpg", (300, 200))
    with Image.open(tmp_path / "a.jpg") as image:
        corrected = correct_orientation(image)
    assert corrected.size == image.size


def test_resize_image_large(tmp_path: Path) -> None:
    _make_image(tmp_path / "a.jpg", (3200, 2400))
    with Image.open(tmp_path / "a.jpg") as image:
        resized, scale = resize_image(image)
    assert max(resized.size) <= MAX_IMAGE_SIZE
    assert 0 < scale < 1.0


def test_resize_image_small_unchanged(tmp_path: Path) -> None:
    _make_image(tmp_path / "a.jpg", (100, 100))
    with Image.open(tmp_path / "a.jpg") as image:
        resized, scale = resize_image(image)
    assert resized.size == image.size
    assert scale == 1.0


def test_check_sharpness(tmp_path: Path) -> None:
    sharp_img = Image.fromarray(
        np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    )
    blurry_img = Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8))
    sharp_score, sharp_blurry = check_sharpness(sharp_img)
    blurry_score, blurry_blurry = check_sharpness(blurry_img)
    assert sharp_blurry is False
    assert blurry_blurry is True
    assert blurry_score < sharp_score


def test_process_directory(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    _make_image(input_dir / "a.jpg", (3200, 2400))
    _make_image(input_dir / "b.png", (100, 100))

    results = process_directory(input_dir, output_dir)

    assert len(results) == 2
    for result in results:
        assert result["success"] is True
        assert "blur_score" in result
        assert "size_after" in result
        assert "processed_at" in result

    assert (output_dir / "images" / "a.png").exists()
    assert (output_dir / "images" / "b.png").exists()
    assert (output_dir / "metadata" / "meta.json").exists()

    meta_path = output_dir / "metadata" / "meta.json"
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert len(data) == 2


def test_main_uses_project_root(monkeypatch) -> None:
    paths = {}

    def capture_paths(input_dir, output_dir):
        paths["input"] = Path(input_dir)
        paths["output"] = Path(output_dir)

    monkeypatch.setattr(image_processor, "process_directory", capture_paths)
    image_processor.main()

    assert INPUT_DIR == PROJECT_ROOT / "data" / "input" / "original"
    assert PROCESSED_DIR == PROJECT_ROOT / "data" / "processed"
    assert OUTPUT_DIR == PROJECT_ROOT / "data" / "outputs"
    assert paths == {
        "input": INPUT_DIR,
        "output": PROCESSED_DIR,
    }


def test_process_directory_records_failure(tmp_path: Path) -> None:
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "corrupt.png").write_bytes(b"not a real png")

    results = process_directory(input_dir, output_dir)

    assert len(results) == 1
    assert results[0]["success"] is False
    assert "error" in results[0]
