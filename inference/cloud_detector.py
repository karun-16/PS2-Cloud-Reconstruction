"""Baseline cloud detection utilities for PS2.

This is a lightweight, deterministic cloud-mask baseline used only to validate
pipeline wiring. It is not the future generative reconstruction model.
"""

from __future__ import annotations

from dataclasses import dataclass


class CloudDetectionError(RuntimeError):
    """Raised when cloud detection cannot run on an image array."""


@dataclass(frozen=True)
class CloudDetectionConfig:
    """Settings for the baseline brightness/whiteness cloud detector."""

    brightness_threshold: float = 0.72
    whiteness_threshold: float = 0.22


@dataclass(frozen=True)
class CloudDetectionResult:
    """Cloud-mask result and simple coverage statistic."""

    mask: "object"
    cloud_coverage: float
    config: CloudDetectionConfig

    @property
    def cloud_coverage_percent(self) -> float:
        """Return cloud coverage as a percentage."""
        return self.cloud_coverage * 100.0


def detect_cloud_mask(
    image_array: "object",
    config: CloudDetectionConfig | None = None,
) -> CloudDetectionResult:
    """Detect clouds with a simple brightness and whiteness heuristic.

    Bright, low-saturation pixels are marked as cloud. This gives the pipeline
    a concrete mask artifact today, while leaving model-based detection and
    reconstruction for later work.
    """
    import numpy as np

    detector_config = config or CloudDetectionConfig()
    _validate_detector_config(detector_config)

    array = np.asarray(image_array)
    if array.ndim != 3 or array.shape[-1] < 3:
        raise CloudDetectionError(
            f"Expected an image with at least 3 channels, got shape {array.shape}."
        )

    normalized = _normalize_to_unit_range(array[..., :3])
    brightness = normalized.mean(axis=-1)
    channel_range = normalized.max(axis=-1) - normalized.min(axis=-1)

    bright_cloud = brightness >= detector_config.brightness_threshold
    white_cloud = channel_range <= detector_config.whiteness_threshold
    very_bright_cloud = brightness >= min(0.92, detector_config.brightness_threshold + 0.15)
    mask = (bright_cloud & white_cloud) | very_bright_cloud

    cloud_coverage = float(mask.mean()) if mask.size else 0.0
    return CloudDetectionResult(
        mask=mask.astype(bool),
        cloud_coverage=cloud_coverage,
        config=detector_config,
    )


def _normalize_to_unit_range(array: "object") -> "object":
    """Normalize image values into the 0-1 range for thresholding."""
    import numpy as np

    numeric_array = np.asarray(array)
    if not np.issubdtype(numeric_array.dtype, np.number):
        raise CloudDetectionError(f"Image dtype must be numeric, got {numeric_array.dtype}.")

    numeric_array = numeric_array.astype("float32", copy=False)

    finite_mask = np.isfinite(numeric_array)
    if not finite_mask.any():
        raise CloudDetectionError("Image contains no finite numeric values.")

    if numeric_array.max() > 1.0:
        dtype_max = _dtype_max_value(array)
        numeric_array = numeric_array / dtype_max

    return np.clip(numeric_array, 0.0, 1.0)


def _dtype_max_value(array: "object") -> float:
    """Return a safe maximum scale value for integer or floating arrays."""
    import numpy as np

    original = np.asarray(array)
    if np.issubdtype(original.dtype, np.integer):
        return float(np.iinfo(original.dtype).max)

    observed_max = float(np.nanmax(original))
    return observed_max if observed_max > 0 else 1.0


def _validate_detector_config(config: CloudDetectionConfig) -> None:
    """Validate detector thresholds before use."""
    if not 0.0 <= config.brightness_threshold <= 1.0:
        raise CloudDetectionError("Brightness threshold must be between 0 and 1.")
    if not 0.0 <= config.whiteness_threshold <= 1.0:
        raise CloudDetectionError("Whiteness threshold must be between 0 and 1.")
