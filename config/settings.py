"""Central project settings."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

CLOUDY_DIR = DATA_DIR / "cloudy"
CLOUDFREE_DIR = DATA_DIR / "cloudfree"
AUXILIARY_DIR = DATA_DIR / "auxiliary"
MASKS_DIR = DATA_DIR / "masks"
