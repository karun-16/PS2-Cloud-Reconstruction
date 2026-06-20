"""Backward-compatible project settings.

New code should prefer :mod:`config.config`, but these constants remain useful
for older imports and notebooks.
"""

from __future__ import annotations

from .config import load_config


_CONFIG = load_config()

PROJECT_NAME = _CONFIG.project_name
VERSION = _CONFIG.version
PROJECT_ROOT = _CONFIG.project_root

DATA_DIR = _CONFIG.dataset_paths.root
CLOUDY_DIR = _CONFIG.dataset_paths.cloudy
CLOUDFREE_DIR = _CONFIG.dataset_paths.cloudfree
AUXILIARY_DIR = _CONFIG.dataset_paths.auxiliary
MASKS_DIR = _CONFIG.dataset_paths.masks
SAMPLES_DIR = _CONFIG.dataset_paths.samples

OUTPUTS_DIR = _CONFIG.output_paths.root
OUTPUT_MASKS_DIR = _CONFIG.output_paths.masks
PREDICTIONS_DIR = _CONFIG.output_paths.predictions
REPORTS_DIR = _CONFIG.output_paths.reports
CHECKPOINTS_DIR = _CONFIG.output_paths.checkpoints
LOGS_DIR = _CONFIG.output_paths.logs
VISUALIZATIONS_DIR = _CONFIG.output_paths.visualizations
