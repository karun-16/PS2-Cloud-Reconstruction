"""Path helpers used across the project."""

from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    """Return the repository root path."""
    return Path(__file__).resolve().parents[1]


def ensure_directory(path: Path) -> Path:
    """Create a directory if needed and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
