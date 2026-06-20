"""Preprocessing transform placeholders."""

from __future__ import annotations

import numpy as np


def normalize_image_placeholder(image: np.ndarray) -> np.ndarray:
    """Return an image unchanged until normalization policy is finalized."""
    return image
