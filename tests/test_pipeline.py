"""Tests for the integrated cloud-detection pipeline."""

from __future__ import annotations

from pathlib import Path
import json

import numpy as np
from PIL import Image

from config import load_config
from pipeline import run_cloud_detection_pipeline


def test_pipeline_fails_gracefully_when_no_sample_image(tmp_path: Path) -> None:
    """Empty sample folders should produce a graceful failed pipeline result."""
    configuration = load_config(tmp_path)
    configuration.ensure_directories()

    result = run_cloud_detection_pipeline(configuration)

    assert result.status == "FAILED"
    assert not result.completed


def test_pipeline_saves_cloud_mask_for_sample_image(tmp_path: Path) -> None:
    """A supported sample should produce a mask, masked image, and metadata report."""
    configuration = load_config(tmp_path)
    configuration.ensure_directories()

    image_array = np.zeros((8, 8, 3), dtype=np.uint8)
    image_array[:4, :4] = 255
    samples_dir = tmp_path / "data/samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_path = samples_dir / "scene_001.png"
    Image.fromarray(image_array).save(sample_path)

    result = run_cloud_detection_pipeline(configuration)

    assert result.completed
    assert result.detection_result is not None
    assert result.output_paths is not None
    assert result.region_result is not None
    assert result.detection_result.cloud_coverage_percent == 25.0
    assert result.output_paths.cloud_mask_path.is_file()
    assert result.output_paths.masked_image_path is not None
    assert result.output_paths.masked_image_path.is_file()
    assert result.output_paths.region_visualization_path is not None
    assert result.output_paths.region_visualization_path.is_file()
    assert result.output_paths.region_metadata_path is not None
    assert result.output_paths.region_metadata_path.is_file()
    assert result.output_paths.report_path.is_file()
    assert result.output_paths.cloud_mask_path.parent == tmp_path / "outputs"
    assert result.output_paths.masked_image_path.parent == tmp_path / "outputs"
    assert result.output_paths.region_visualization_path.parent == tmp_path / "outputs"

    metadata = json.loads(result.output_paths.region_metadata_path.read_text())
    assert metadata["total_regions"] == 1
    assert metadata["largest_region"] == 16
    assert metadata["average_region_size"] == 16.0
    assert len(metadata["regions"]) == 1


def test_pipeline_processes_every_supported_sample_image(tmp_path: Path) -> None:
    """Every supported image in data/samples should produce pipeline outputs."""
    configuration = load_config(tmp_path)
    configuration.ensure_directories()
    samples_dir = tmp_path / "data/samples"

    image_array = np.zeros((4, 4, 3), dtype=np.uint8)
    Image.fromarray(image_array).save(samples_dir / "a.png")
    Image.fromarray(image_array).save(samples_dir / "b.jpg")
    (samples_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    result = run_cloud_detection_pipeline(configuration)

    assert result.completed
    assert len(result.sample_results) == 2
    assert (tmp_path / "outputs/a_cloud_mask.png").is_file()
    assert (tmp_path / "outputs/a_masked.png").is_file()
    assert (tmp_path / "outputs/a_cloud_regions.png").is_file()
    assert (tmp_path / "outputs/reports/a_cloud_regions.json").is_file()
    assert (tmp_path / "outputs/b_cloud_mask.png").is_file()
    assert (tmp_path / "outputs/b_masked.png").is_file()
    assert (tmp_path / "outputs/b_cloud_regions.png").is_file()
    assert (tmp_path / "outputs/reports/b_cloud_regions.json").is_file()
