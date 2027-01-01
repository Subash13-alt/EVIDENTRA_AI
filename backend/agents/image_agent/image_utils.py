"""Image validation and artifact helper utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

from PIL import Image, ImageOps


SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def validate_and_load_image(image_path: Path) -> Tuple[Image.Image, Dict[str, object]]:
    """Validate an image file using Pillow without modifying the source file."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    with Image.open(image_path) as img:
        img.verify()

    with Image.open(image_path) as img:
        fmt = img.format or image_path.suffix.lstrip(".").upper()
        exif_oriented = ImageOps.exif_transpose(img).convert("RGB")
        info = {
            "width": exif_oriented.width,
            "height": exif_oriented.height,
            "color_mode": "RGB",
            "file_format": fmt,
        }
        return exif_oriented, info
