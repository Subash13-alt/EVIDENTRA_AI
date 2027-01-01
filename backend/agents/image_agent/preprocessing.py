"""Preprocessing pipeline matching EfficientNet-B0 FaceForensics++ C23."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_face_pil(
    image: Image.Image,
    target_size: tuple[int, int] = (224, 224),
    mean: list[float] | None = None,
    std: list[float] | None = None,
) -> torch.Tensor:
    """Resize a PIL RGB image and apply ImageNet normalization -> Tensor (1, 3, H, W)."""
    resized = image.resize(target_size, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    m = np.array(mean, dtype=np.float32) if mean else IMAGENET_MEAN
    s = np.array(std, dtype=np.float32) if std else IMAGENET_STD
    arr = (arr - m) / s
    # HWC -> CHW
    chw = np.transpose(arr, (2, 0, 1))
    return torch.from_numpy(chw).unsqueeze(0)
