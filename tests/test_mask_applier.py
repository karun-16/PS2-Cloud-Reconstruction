"""Tests for cloud-mask application."""

from __future__ import annotations

import numpy as np
import pytest

from inference.mask_applier import MaskApplicationError, apply_cloud_mask


def test_apply_cloud_mask_blacks_cloud_pixels_only() -> None:
    """Cloud pixels should become black while clear pixels remain unchanged."""
    image = np.array(
        [
            [[10, 20, 30], [40, 50, 60]],
            [[70, 80, 90], [100, 110, 120]],
        ],
        dtype=np.uint8,
    )
    cloud_mask = np.array(
        [
            [False, True],
            [False, True],
        ]
    )

    masked = apply_cloud_mask(image=image, cloud_mask=cloud_mask)

    assert masked.shape == image.shape
    assert masked.dtype == image.dtype
    assert masked[0, 0].tolist() == [10, 20, 30]
    assert masked[1, 0].tolist() == [70, 80, 90]
    assert masked[0, 1].tolist() == [0, 0, 0]
    assert masked[1, 1].tolist() == [0, 0, 0]


def test_apply_cloud_mask_rejects_mismatched_dimensions() -> None:
    """Image and cloud mask dimensions must be identical."""
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    cloud_mask = np.zeros((2, 2), dtype=bool)

    with pytest.raises(MaskApplicationError):
        apply_cloud_mask(image=image, cloud_mask=cloud_mask)
