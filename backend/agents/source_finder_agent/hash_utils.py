"""Perceptual hashing (pHash) utilities using ImageHash + Pillow."""
from __future__ import annotations

from pathlib import Path

from PIL import Image


def compute_phash_hex(image_path: Path, hash_size: int = 8) -> str:
    """Compute a 64-bit pHash hex string for an image."""
    import imagehash

    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        h = imagehash.phash(rgb, hash_size=hash_size)
        return str(h)


def phash_hamming_distance(hex_a: str, hex_b: str) -> int:
    import imagehash

    ha = imagehash.hex_to_hash(hex_a)
    hb = imagehash.hex_to_hash(hex_b)
    return int(ha - hb)


def distance_to_similarity(distance: int, bits: int = 64) -> float:
    return round(max(0.0, 1.0 - (distance / float(bits))), 4)
