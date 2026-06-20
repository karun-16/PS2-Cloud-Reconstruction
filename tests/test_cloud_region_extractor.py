"""Tests for connected cloud-region extraction."""

from __future__ import annotations

import numpy as np
import pytest

from inference.cloud_region_extractor import (
    CloudRegionExtractionError,
    extract_cloud_regions,
)


def test_extract_cloud_regions_computes_component_metadata() -> None:
    """Cloud-region extraction should report area, centroid, and bounds."""
    image = np.zeros((6, 6, 3), dtype=np.uint8)
    cloud_mask = np.zeros((6, 6), dtype=bool)
    cloud_mask[0:2, 0:2] = True
    cloud_mask[4:6, 4:6] = True

    result = extract_cloud_regions(image=image, cloud_mask=cloud_mask)

    assert result.total_regions == 2
    assert result.largest_region == 4
    assert result.average_region_size == 4.0
    assert result.cloud_coverage_percent == pytest.approx(22.2222, rel=1e-3)
    assert result.visualization.shape == image.shape

    first_region = result.regions[0]
    assert first_region.area == 4
    assert first_region.centroid == pytest.approx((0.5, 0.5))
    assert first_region.bounding_box == (0, 0, 2, 2)
    assert first_region.contour


def test_extract_cloud_regions_rejects_mismatched_dimensions() -> None:
    """Image and mask dimensions must match."""
    image = np.zeros((6, 6, 3), dtype=np.uint8)
    cloud_mask = np.zeros((4, 4), dtype=bool)

    with pytest.raises(CloudRegionExtractionError):
        extract_cloud_regions(image=image, cloud_mask=cloud_mask)
