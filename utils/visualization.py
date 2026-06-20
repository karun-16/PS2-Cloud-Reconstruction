"""Visualization helpers for cloud and missing-region outputs."""

from __future__ import annotations


class VisualizationError(RuntimeError):
    """Raised when a visualization cannot be generated."""


def create_cloud_overlay(
    *,
    image: "object",
    cloud_mask: "object",
    alpha: float = 0.35,
) -> "object":
    """Create an RGB overlay with semi-transparent cloud fill and red boundaries."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise VisualizationError(
            "Cloud overlay generation requires opencv-python and numpy."
        ) from exc

    if not 0.0 <= alpha <= 1.0:
        raise VisualizationError("Overlay alpha must be between 0 and 1.")

    image_array = np.asarray(image)
    mask_array = _normalize_mask_shape(mask=cloud_mask, np=np)
    _validate_image_and_mask(image_array=image_array, mask_array=mask_array)

    binary_mask = (mask_array > 0).astype("uint8")
    overlay_base = image_array.copy()
    red_layer = image_array.copy()
    red_layer[binary_mask.astype(bool)] = (255, 0, 0)

    blended = cv2.addWeighted(red_layer, alpha, overlay_base, 1.0 - alpha, 0)
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if contours:
        cv2.drawContours(
            blended,
            contours,
            contourIdx=-1,
            color=(255, 0, 0),
            thickness=2,
        )

    return blended.astype(image_array.dtype, copy=False)


def _normalize_mask_shape(*, mask: "object", np: "object") -> "object":
    """Convert supported mask inputs into a 2D array."""
    mask_array = np.asarray(mask)

    if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
        return mask_array[..., 0]

    return mask_array


def _validate_image_and_mask(*, image_array: "object", mask_array: "object") -> None:
    """Validate image and mask compatibility."""
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise VisualizationError(
            f"Expected an RGB image with shape (H, W, 3), got {image_array.shape}."
        )

    if mask_array.ndim != 2:
        raise VisualizationError(
            f"Expected a 2D binary cloud mask, got shape {mask_array.shape}."
        )

    if image_array.shape[:2] != mask_array.shape:
        raise VisualizationError(
            "Image and cloud mask dimensions must match. "
            f"Image: {image_array.shape[:2]}, Mask: {mask_array.shape}."
        )
