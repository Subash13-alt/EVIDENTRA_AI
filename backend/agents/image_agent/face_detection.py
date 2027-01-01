"""OpenCV-based face detection and face crop utilities."""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from agents.image_agent.schemas import FaceBox


def _get_face_cascade() -> Optional[cv2.CascadeClassifier]:
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    clf = cv2.CascadeClassifier(cascade_path)
    if clf.empty():
        return None
    return clf


def detect_faces(image: Image.Image) -> List[FaceBox]:
    """Detect frontal faces in a PIL RGB image using OpenCV Haar Cascade."""
    clf = _get_face_cascade()
    if clf is None:
        return []

    rgb = np.array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    rects = clf.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(32, 32),
    )
    boxes: List[FaceBox] = []
    if len(rects) == 0:
        return boxes

    for x, y, w, h in rects:
        boxes.append(FaceBox(x=int(x), y=int(y), w=int(w), h=int(h)))
    # Largest face first
    boxes.sort(key=lambda b: b.w * b.h, reverse=True)
    return boxes


def crop_face_with_margin(
    image: Image.Image,
    box: FaceBox,
    margin_ratio: float = 0.25,
) -> Tuple[Image.Image, FaceBox]:
    """Crop the face bounding box with a margin matching FF++ face-crop conventions."""
    w_img, h_img = image.size
    mx = int(box.w * margin_ratio)
    my = int(box.h * margin_ratio)
    x1 = max(0, box.x - mx)
    y1 = max(0, box.y - my)
    x2 = min(w_img, box.x + box.w + mx)
    y2 = min(h_img, box.y + box.h + my)
    cropped = image.crop((x1, y1, x2, y2))
    return cropped, FaceBox(x=x1, y=y1, w=x2 - x1, h=y2 - y1, confidence=box.confidence)
