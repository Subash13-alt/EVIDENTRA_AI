"""Unit tests for Source Finder Agent."""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw

from agents.source_finder_agent.source_finder_agent import SourceFinderAgent
from app.config import Settings
from app.schemas import ExecutionStatus, MediaModality


def _draw_pattern(path: Path) -> None:
    img = Image.new("RGB", (128, 128), color=(20, 30, 50))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 100, 100], fill=(200, 180, 40))
    draw.ellipse([40, 40, 90, 90], fill=(40, 150, 220))
    img.save(path)


def test_source_finder_empty_archive_reports_dataset_missing(tmp_path: Path):
    query = tmp_path / "query.png"
    _draw_pattern(query)

    agent = SourceFinderAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    agent.source_root = tmp_path / "empty_source_root"
    (agent.source_root / "originals").mkdir(parents=True)
    agent.index_file = tmp_path / "ref_index.json"

    res = agent.find_sources(query, modality=MediaModality.IMAGE)
    assert res.execution_status == ExecutionStatus.DATASET_MISSING
    assert res.details["reference_count"] == 0


def test_source_finder_matches_local_reference_image(tmp_path: Path):
    orig_dir = tmp_path / "originals"
    orig_dir.mkdir()
    ref_img = orig_dir / "original_scene.png"
    _draw_pattern(ref_img)

    query = tmp_path / "recompressed.jpg"
    with Image.open(ref_img) as im:
        im.save(query, format="JPEG", quality=70)

    agent = SourceFinderAgent(Settings(DATABASE_PATH=str(tmp_path / "test.db")))
    agent.source_root = tmp_path
    agent.index_file = tmp_path / "ref_index.json"

    res = agent.find_sources(query, modality=MediaModality.IMAGE)
    assert res.execution_status == ExecutionStatus.COMPLETED
    assert res.details["reference_count"] == 1
    assert len(res.details["matches"]) == 1
    assert res.details["matches"][0]["filename"] == "original_scene.png"
    assert res.details["matches"][0]["similarity"] >= 0.85
