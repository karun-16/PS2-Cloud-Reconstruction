"""Tests for PS2 configuration architecture."""

from __future__ import annotations

from pathlib import Path

from config import load_config


def test_config_creates_required_directories(tmp_path: Path) -> None:
    """Configuration should create dataset and output folders when missing."""
    configuration = load_config(tmp_path)

    created_directories = configuration.ensure_directories()
    status = configuration.verify(created_directories)

    assert status.is_valid
    assert created_directories
    assert (tmp_path / "data/cloudy").is_dir()
    assert (tmp_path / "data/cloudfree").is_dir()
    assert (tmp_path / "data/auxiliary").is_dir()
    assert (tmp_path / "data/masks").is_dir()
    assert (tmp_path / "data/samples").is_dir()
    assert (tmp_path / "outputs/masks").is_dir()
    assert (tmp_path / "outputs/logs").is_dir()
    assert (tmp_path / "outputs/predictions").is_dir()


def test_config_keeps_model_as_placeholder(tmp_path: Path) -> None:
    """Model configuration should remain a placeholder at this stage."""
    configuration = load_config(tmp_path)

    assert configuration.model_placeholder.status == "PLACEHOLDER_ONLY"
    assert not configuration.model_placeholder.is_implemented
