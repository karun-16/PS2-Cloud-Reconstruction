"""Image loading utilities for the PS2 pipeline.

This module keeps image IO separate from preprocessing. It loads a sample image
into a NumPy array but does not tile, normalize datasets, augment data, or
perform reconstruction-oriented preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class ImageLoadError(RuntimeError):
    """Raised when an image cannot be loaded for pipeline execution."""


@dataclass(frozen=True)
class LoadedImage:
    """In-memory representation of one loaded image."""

    path: Path
    array: "object"
    mode: str

    @property
    def shape(self) -> tuple[int, ...]:
        """Return the image array shape."""
        return tuple(self.array.shape)

    @property
    def height(self) -> int:
        """Return image height in pixels."""
        return int(self.array.shape[0])

    @property
    def width(self) -> int:
        """Return image width in pixels."""
        return int(self.array.shape[1])


def load_sample_image(image_path: Path) -> LoadedImage:
    """Load one image file into an RGB-like NumPy array.

    The project supports satellite-friendly formats through Pillow for this
    integration stage. Rasterio can be added later for richer geospatial
    metadata handling without changing the pipeline contract.
    """
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise ImageLoadError(
            "Image loading requires numpy and pillow. Install project requirements."
        ) from exc

    if not image_path.exists():
        raise ImageLoadError(f"Sample image not found: {image_path}")
    if not image_path.is_file():
        raise ImageLoadError(f"Sample image path is not a file: {image_path}")

    try:
        with Image.open(image_path) as image:
            mode = image.mode
            array = np.asarray(image)
    except OSError as exc:
        raise ImageLoadError(f"Could not read image {image_path}: {exc}") from exc

    array = _ensure_channel_last(array)
    return LoadedImage(path=image_path, array=array, mode=mode)


def _ensure_channel_last(array: "object") -> "object":
    """Convert grayscale or alpha images into a detector-friendly shape."""
    import numpy as np

    if array.ndim == 2:
        return np.stack((array, array, array), axis=-1)

    if array.ndim == 3 and array.shape[-1] >= 3:
        return array[..., :3]

    raise ImageLoadError(f"Unsupported image shape: {array.shape}")
