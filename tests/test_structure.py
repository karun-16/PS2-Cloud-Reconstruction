"""Tests for the initial project scaffold."""

from __future__ import annotations

from pathlib import Path

from main import verify_project_structure


def test_project_structure_is_valid() -> None:
    """Ensure the required scaffold exists."""
    project_root = Path(__file__).resolve().parents[1]
    verify_project_structure(project_root)
