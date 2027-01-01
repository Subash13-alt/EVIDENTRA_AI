"""Unit tests for Image Detection Agent."""
from __future__ import annotations

from pathlib import Path
from PIL import Image

from agents.image_agent.image_agent import ImageDetectionAgent
from agents.image_agent.preprocessing import preprocess_face_pil
from app.config import Settings
from app.schemas import ExecutionStatus, FindingSeverity


def test_image_preprocessing_shape():
    img = Image.new("RGB", (320, 240), color=(120, 80, 200))
    tensor = preprocess_face_pil(img)
    assert tuple(tensor.shape) == (1, 3, 224, 224)


def test_image_agent_missing_model_reports_unavailable(tmp_path: Path):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (128, 128), color=(40, 100, 180)).save(img_path)

    settings = Settings(DATABASE_PATH=str(tmp_path / "test.db"))
    agent = ImageDetectionAgent(settings)
    # Force non-existent model dir
    agent.detector.weights_path = tmp_path / "missing_weights.pth"

    res = agent.analyze_image(img_path, investigation_id="TEST-IMG")
    assert res.execution_status == ExecutionStatus.MODEL_UNAVAILABLE
    assert res.finding_status == FindingSeverity.INCONCLUSIVE
    assert res.score is None
    assert res.details["outside_supported_domain"] is True


def test_image_agent_corrupted_file_fails_safely(tmp_path: Path):
    bad_path = tmp_path / "corrupt.png"
    bad_path.write_bytes(b"not-a-real-png")
    agent = ImageDetectionAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    res = agent.analyze_image(bad_path, investigation_id="TEST-BAD")
    assert res.execution_status == ExecutionStatus.FAILED
    assert res.score is None
