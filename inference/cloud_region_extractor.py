"""Cloud-region extraction from binary masks.

This module prepares structured cloud-region metadata for future reconstruction
stages. It does not reconstruct, inpaint, synthesize, or alter missing pixels.
"""

from __future__ import annotations

from dataclasses import dataclass


class CloudRegionExtractionError(RuntimeError):
    """Raised when cloud regions cannot be extracted from a mask."""


@dataclass(frozen=True)
class CloudRegion:
    """Metadata for one connected cloud component."""

    id: int
    area: int
    centroid: tuple[float, float]
    bounding_box: tuple[int, int, int, int]
    contour: tuple[tuple[int, int], ...]

    def to_json_dict(self) -> dict[str, object]:
        """Return JSON-safe region metadata."""
        x, y, width, height = self.bounding_box
        centroid_x, centroid_y = self.centroid

        return {
            "id": self.id,
            "area": self.area,
            "centroid": {
                "x": round(centroid_x, 4),
                "y": round(centroid_y, 4),
            },
            "bounding_box": {
                "x": x,
                "y": y,
                "width": width,
                "height": height,
            },
        }


@dataclass(frozen=True)
class CloudRegionExtractionResult:
    """Region metadata and visualization output from one binary cloud mask."""

    regions: tuple[CloudRegion, ...]
    cloud_coverage: float
    largest_region: int
    average_region_size: float
    visualization: "object"

    @property
    def total_regions(self) -> int:
        """Return the number of connected cloud components."""
        return len(self.regions)

    @property
    def cloud_coverage_percent(self) -> float:
        """Return cloud coverage as a percentage."""
        return self.cloud_coverage * 100.0

    def to_json_dict(self) -> dict[str, object]:
        """Return JSON-safe cloud-region metadata."""
        return {
            "total_regions": self.total_regions,
            "cloud_coverage": round(self.cloud_coverage_percent, 4),
            "largest_region": self.largest_region,
            "average_region_size": round(self.average_region_size, 4),
            "regions": [region.to_json_dict() for region in self.regions],
        }


def extract_cloud_regions(
    *,
    image: "object",
    cloud_mask: "object",
) -> CloudRegionExtractionResult:
    """Extract connected cloud regions and draw boundaries on the source image."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise CloudRegionExtractionError(
            "Cloud-region extraction requires opencv-python and numpy."
        ) from exc

    image_array = np.asarray(image)
    mask_array = np.asarray(cloud_mask)
    if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
        mask_array = mask_array[..., 0]

    _validate_inputs(image_array=image_array, mask_array=mask_array)

    binary_mask = _to_binary_mask(mask_array, cv2=cv2, np=np)
    regions = _extract_regions(binary_mask=binary_mask, cv2=cv2, np=np)
    visualization = _draw_region_boundaries(
        image_array=image_array,
        regions=regions,
        cv2=cv2,
        np=np,
    )

    cloud_coverage = float(binary_mask.mean()) if binary_mask.size else 0.0
    areas = [region.area for region in regions]
    largest_region = max(areas, default=0)
    average_region_size = float(sum(areas) / len(areas)) if areas else 0.0

    return CloudRegionExtractionResult(
        regions=regions,
        cloud_coverage=cloud_coverage,
        largest_region=largest_region,
        average_region_size=average_region_size,
        visualization=visualization,
    )


def _validate_inputs(*, image_array: "object", mask_array: "object") -> None:
    """Validate image/mask shape compatibility."""
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise CloudRegionExtractionError(
            f"Expected an RGB image with shape (H, W, 3), got {image_array.shape}."
        )

    if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
        mask_array = mask_array[..., 0]

    if mask_array.ndim != 2:
        raise CloudRegionExtractionError(
            f"Expected a 2D binary cloud mask, got shape {mask_array.shape}."
        )

    if image_array.shape[:2] != mask_array.shape:
        raise CloudRegionExtractionError(
            "Image and cloud mask dimensions must match. "
            f"Image: {image_array.shape[:2]}, Mask: {mask_array.shape}."
        )


def _to_binary_mask(mask_array: "object", *, cv2: "object", np: "object") -> "object":
    """Convert a mask into a uint8 binary image for OpenCV."""
    numeric_mask = np.asarray(mask_array)

    if not np.issubdtype(numeric_mask.dtype, np.number) and numeric_mask.dtype != bool:
        raise CloudRegionExtractionError(
            f"Cloud mask dtype must be numeric or boolean, got {numeric_mask.dtype}."
        )

    positive_mask = (numeric_mask > 0).astype("uint8")
    _, thresholded = cv2.threshold(positive_mask, 0, 1, cv2.THRESH_BINARY)

    return thresholded


def _extract_regions(
    *,
    binary_mask: "object",
    cv2: "object",
    np: "object",
) -> tuple[CloudRegion, ...]:
    """Extract connected components and contours from a binary mask."""
    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask,
        connectivity=8,
    )
    contours_by_label = _map_contours_by_label(
        binary_mask=binary_mask,
        labels=labels,
        cv2=cv2,
        np=np,
    )
    regions: list[CloudRegion] = []

    for component_label in range(1, component_count):
        area = int(stats[component_label, cv2.CC_STAT_AREA])
        if area <= 0:
            continue

        x = int(stats[component_label, cv2.CC_STAT_LEFT])
        y = int(stats[component_label, cv2.CC_STAT_TOP])
        width = int(stats[component_label, cv2.CC_STAT_WIDTH])
        height = int(stats[component_label, cv2.CC_STAT_HEIGHT])
        centroid_x = float(centroids[component_label][0])
        centroid_y = float(centroids[component_label][1])
        contour_points = _flatten_contour(
            contour=contours_by_label.get(component_label),
            np=np,
        )

        regions.append(
            CloudRegion(
                id=len(regions) + 1,
                area=area,
                centroid=(centroid_x, centroid_y),
                bounding_box=(x, y, width, height),
                contour=contour_points,
            )
        )

    return tuple(regions)


def _map_contours_by_label(
    *,
    binary_mask: "object",
    labels: "object",
    cv2: "object",
    np: "object",
) -> dict[int, "object"]:
    """Find contours once and associate each contour with a component label."""
    contours, _ = cv2.findContours(
        binary_mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    contours_by_label: dict[int, object] = {}

    if not contours:
        return contours_by_label

    for contour in contours:
        contour_array = np.asarray(contour).reshape(-1, 2)
        if contour_array.size == 0:
            continue

        x = int(contour_array[0][0])
        y = int(contour_array[0][1])
        component_label = int(labels[y, x])
        if component_label <= 0:
            continue

        previous_contour = contours_by_label.get(component_label)
        if previous_contour is None or cv2.contourArea(contour) > cv2.contourArea(
            previous_contour
        ):
            contours_by_label[component_label] = contour

    return contours_by_label


def _flatten_contour(
    *,
    contour: "object | None",
    np: "object",
) -> tuple[tuple[int, int], ...]:
    """Flatten an OpenCV contour array into integer coordinate tuples."""
    if contour is None:
        return ()

    contour_array = np.asarray(contour).reshape(-1, 2)

    return tuple((int(point[0]), int(point[1])) for point in contour_array)


def _draw_region_boundaries(
    *,
    image_array: "object",
    regions: tuple[CloudRegion, ...],
    cv2: "object",
    np: "object",
) -> "object":
    """Draw cloud-region contours on a copy of the original RGB image."""
    visualization = np.asarray(image_array).copy()
    contour_arrays = [
        np.asarray(region.contour, dtype="int32").reshape(-1, 1, 2)
        for region in regions
        if region.contour
    ]

    if contour_arrays:
        cv2.drawContours(
            visualization,
            contour_arrays,
            contourIdx=-1,
            color=(255, 0, 0),
            thickness=2,
        )

    return visualization
