"""Cloud-mask application utilities.

This module prepares reconstruction inputs only. It does not inpaint,
hallucinate, synthesize, or reconstruct pixels. Cloud pixels are set to black
and all non-cloud pixels are preserved exactly.
"""

from __future__ import annotations


class MaskApplicationError(RuntimeError):
    """Raised when a cloud mask cannot be applied to an image."""


def apply_cloud_mask(image: "object", cloud_mask: "object") -> "object":
    """Apply a binary cloud mask to an RGB image.

    Cloud pixels are set to black ``(0, 0, 0)``. Non-cloud pixels remain
    unchanged. The returned image keeps the same height, width, channel count,
    and dtype as the RGB input image.
    """
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise MaskApplicationError(
            "Cloud-mask application requires opencv-python and numpy."
        ) from exc

    image_array = np.asarray(image)
    mask_array = np.asarray(cloud_mask)

    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise MaskApplicationError(
            f"Expected an RGB image with shape (H, W, 3), got {image_array.shape}."
        )

    if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
        mask_array = mask_array[..., 0]

    if mask_array.ndim != 2:
        raise MaskApplicationError(
            f"Expected a 2D binary cloud mask, got shape {mask_array.shape}."
        )

    if image_array.shape[:2] != mask_array.shape:
        raise MaskApplicationError(
            "Image and cloud mask dimensions must match. "
            f"Image: {image_array.shape[:2]}, Mask: {mask_array.shape}."
        )

    binary_mask = _to_binary_mask(mask_array, cv2=cv2, np=np)
    masked_image = image_array.copy()
    masked_image[binary_mask] = (0, 0, 0)

    return masked_image


def _to_binary_mask(mask_array: "object", *, cv2: "object", np: "object") -> "object":
    """Convert any positive mask values to a boolean cloud mask."""
    numeric_mask = np.asarray(mask_array)

    if not np.issubdtype(numeric_mask.dtype, np.number) and numeric_mask.dtype != bool:
        raise MaskApplicationError(
            f"Cloud mask dtype must be numeric or boolean, got {numeric_mask.dtype}."
        )

    positive_mask = (numeric_mask > 0).astype("uint8")
    _, thresholded = cv2.threshold(positive_mask, 0, 1, cv2.THRESH_BINARY)

    return thresholded.astype(bool)
