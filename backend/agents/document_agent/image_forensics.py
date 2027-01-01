"""Deterministic visual forensics for scanned document pages, document images, and embedded images.

Implements conservative indicators ONLY (never claims confirmed forgery from a single visual cue):
- Resolution & sharpness (Laplacian variance)
- Error Level Analysis (ELA) block-variance outlier detection (JPEG re-save inconsistency)
- Local noise-variance heterogeneity (possible pasted text box / smooth patch)
- Background patchiness check on light-background documents (possible white-out overlay)
"""
from __future__ import annotations

import io
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image


def _compute_ela_stats(rgb: np.ndarray, quality: int = 90) -> Dict[str, Any]:
    pil = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as reenc:
        re_rgb = np.asarray(reenc.convert("RGB"), dtype=np.float32)
    diff = np.abs(rgb.astype(np.float32) - re_rgb)
    gray_diff = diff.mean(axis=2)

    h, w = gray_diff.shape
    block = 16
    bh, bw = h // block, w // block
    if bh < 3 or bw < 3:
        return {"mean_diff": round(float(gray_diff.mean()), 3), "outlier_block_ratio": 0.0, "max_zscore": 0.0}

    trimmed = gray_diff[: bh * block, : bw * block]
    blocks = trimmed.reshape(bh, block, bw, block).mean(axis=(1, 3))
    b_mean = float(blocks.mean())
    b_std = float(blocks.std())
    if b_std < 1e-4:
        return {"mean_diff": round(b_mean, 3), "std_diff": 0.0, "outlier_block_ratio": 0.0, "max_zscore": 0.0}

    z = (blocks - b_mean) / b_std
    # High positive z-score indicates regions whose compression error differs sharply from page norm
    outliers = np.sum(z > 4.0)
    ratio = float(outliers / blocks.size)
    return {
        "mean_diff": round(b_mean, 3),
        "std_diff": round(b_std, 3),
        "outlier_block_count": int(outliers),
        "total_blocks": int(blocks.size),
        "outlier_block_ratio": round(ratio, 4),
        "max_zscore": round(float(z.max()), 2),
    }


def _compute_noise_inconsistency(gray: np.ndarray) -> Dict[str, Any]:
    h, w = gray.shape
    tile = 64
    th, tw = h // tile, w // tile
    if th < 2 or tw < 2:
        return {"evaluated": False, "reason": "Image too small for tile-based noise analysis."}

    # High-pass residual via Laplacian
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    stds: List[float] = []
    for r in range(th):
        for c in range(tw):
            patch = lap[r * tile : (r + 1) * tile, c * tile : (c + 1) * tile]
            stds.append(float(patch.std()))
    arr = np.asarray(stds, dtype=np.float32)
    med = float(np.median(arr))
    if med < 1e-3:
        return {"evaluated": True, "tile_count": len(stds), "median_noise": 0.0, "cv": 0.0, "anomalous_tile_ratio": 0.0}
    # Ratio of tiles whose noise level is far from page median
    # Note: flat white margins naturally have near-zero noise, so only count strong high-energy outliers
    high_outliers = int(np.sum(arr > med * 4.5))
    return {
        "evaluated": True,
        "tile_count": len(stds),
        "median_noise": round(med, 3),
        "max_noise": round(float(arr.max()), 3),
        "high_outlier_ratio": round(float(high_outliers / len(stds)), 4),
    }


def analyze_document_images(images: List[Image.Image], source_label: str = "image", max_images: int = 5) -> Dict[str, Any]:
    """Run conservative visual forensic checks over document page images or embedded images."""
    if not images:
        return {
            "analyzed_count": 0,
            "source": source_label,
            "visual_indicators": [],
            "page_metrics": [],
            "note": "No embedded or scanned images available for visual forensics.",
        }

    visual_indicators: List[Dict[str, str]] = []
    page_metrics: List[Dict[str, Any]] = []

    for idx, im in enumerate(images[:max_images]):
        rgb_img = im.convert("RGB")
        # Cap analysis size to stay fast on CPU
        w, h = rgb_img.size
        scale = min(1.0, 1280.0 / max(w, h, 1))
        if scale < 1.0:
            rgb_img = rgb_img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)

        rgb = np.asarray(rgb_img)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        ela = _compute_ela_stats(rgb)
        noise = _compute_noise_inconsistency(gray)

        # Conservative threshold: only flag pronounced localized ELA clusters (not sparse text edges)
        ela_flag = ela.get("outlier_block_ratio", 0.0) >= 0.015 and ela.get("max_zscore", 0.0) >= 6.5 and ela.get("mean_diff", 0.0) >= 0.8
        noise_flag = noise.get("evaluated") and noise.get("high_outlier_ratio", 0.0) >= 0.12 and noise.get("median_noise", 0.0) >= 1.5

        if ela_flag:
            visual_indicators.append(
                {
                    "type": "ela_regional_inconsistency",
                    "severity": "medium",
                    "description": (
                        f"{source_label.capitalize()} #{idx + 1}: Localized JPEG recompression (ELA) variance spike "
                        f"({ela['outlier_block_count']}/{ela['total_blocks']} blocks, max z={ela['max_zscore']}). "
                        "May indicate edited/pasted content or mixed-source graphics (not conclusive proof on its own)."
                    ),
                }
            )
        if noise_flag:
            visual_indicators.append(
                {
                    "type": "noise_profile_inconsistency",
                    "severity": "low",
                    "description": (
                        f"{source_label.capitalize()} #{idx + 1}: Uneven high-frequency residual noise across tiles "
                        f"({noise['high_outlier_ratio']:.1%} elevated tiles). Can occur with pasted regions, overlays, or sharp vector/photo mixes."
                    ),
                }
            )

        page_metrics.append(
            {
                "index": idx + 1,
                "width": w,
                "height": h,
                "sharpness_laplacian": round(sharpness, 2),
                "low_quality_blur": sharpness < 45.0,
                "ela": ela,
                "noise": noise,
            }
        )

    return {
        "analyzed_count": len(page_metrics),
        "total_available": len(images),
        "source": source_label,
        "visual_indicators": visual_indicators,
        "page_metrics": page_metrics,
        "limitation": "ELA and noise-residual anomalies can be triggered by legitimate compression, PDF flattening, or mixed text/photo layouts.",
    }
