"""Tests for dataset folder reporting utilities."""

from __future__ import annotations

from pathlib import Path

from dataset_manager import DatasetManager


def _create_dataset_dirs(project_root: Path) -> None:
    for relative_path in (
        "data/cloudy",
        "data/cloudfree",
        "data/auxiliary",
        "data/masks",
    ):
        (project_root / relative_path).mkdir(parents=True, exist_ok=True)


def test_dataset_manager_ignores_scaffold_files(tmp_path: Path) -> None:
    """Empty scaffold folders should be reported as empty, not as one .gitkeep file."""
    _create_dataset_dirs(tmp_path)
    (tmp_path / "data/cloudy/.gitkeep").touch()
    (tmp_path / "data/cloudfree/.gitkeep").touch()

    report = DatasetManager(tmp_path).build_report()

    assert report.folders["cloudy"].count == 0
    assert report.folders["cloudfree"].count == 0
    assert not report.is_valid


def test_dataset_manager_detects_missing_pairs(tmp_path: Path) -> None:
    """Unmatched cloudy/cloudfree filenames should be surfaced in the report."""
    _create_dataset_dirs(tmp_path)
    (tmp_path / "data/cloudy/scene_001.tif").touch()
    (tmp_path / "data/cloudy/scene_002.tif").touch()
    (tmp_path / "data/cloudfree/scene_001.tif").touch()
    (tmp_path / "data/cloudfree/scene_003.tif").touch()

    report = DatasetManager(tmp_path).build_report()

    assert report.missing_cloudfree == ("scene_002.tif",)
    assert report.missing_cloudy == ("scene_003.tif",)
    assert report.missing_pairs_count == 2
    assert not report.is_valid
