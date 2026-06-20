"""Missing-region extraction for reconstruction-ready inputs.

This module converts a binary cloud mask into the artifacts needed by a future
Generative AI reconstruction stage:

- a 0/255 missing-pixel mask,
- a masked RGB image where cloud pixels are black,
- cloud-region statistics,
- a red cloud overlay visualization.

It does not reconstruct, inpaint, synthesize, or hallucinate pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from inference.cloud_region_extractor import (
    CloudRegionExtractionError,
    CloudRegionExtractionResult,
    extract_cloud_regions,
)
from inference.mask_applier import MaskApplicationError, apply_cloud_mask
from preprocessing.image_io import ImageLoadError, load_sample_image
from utils.visualization import VisualizationError, create_cloud_overlay


class MissingRegionExtractionError(RuntimeError):
    """Raised when missing regions cannot be prepared."""


@dataclass(frozen=True)
class MissingRegionInputs:
    """Loaded original image and binary cloud mask inputs."""

    image: "object"
    cloud_mask: "object"


@dataclass(frozen=True)
class MissingRegionStatistics:
    """Summary statistics for cloud-covered missing regions."""

    cloud_area: int
    total_regions: int
    largest_region: int
    smallest_region: int
    average_region_size: float
    cloud_percentage: float

    def to_json_dict(self) -> dict[str, object]:
        """Return JSON-safe cloud statistics."""
        return {
            "cloud_area": self.cloud_area,
            "total_regions": self.total_regions,
            "largest_region": self.largest_region,
            "smallest_region": self.smallest_region,
            "average_region_size": round(self.average_region_size, 4),
            "cloud_coverage": round(self.cloud_percentage, 4),
        }


@dataclass(frozen=True)
class MissingRegionExtractionResult:
    """Reconstruction-ready missing-region artifacts."""

    missing_pixel_mask: "object"
    masked_image: "object"
    overlay_image: "object"
    statistics: MissingRegionStatistics
    region_result: CloudRegionExtractionResult

    def to_json_dict(self) -> dict[str, object]:
        """Return metadata in the requested JSON structure."""
        metadata = self.statistics.to_json_dict()
        metadata["regions"] = [
            region.to_json_dict() for region in self.region_result.regions
        ]
        return metadata


def load_missing_region_inputs(
    *,
    image_path: Path,
    cloud_mask_path: Path,
) -> MissingRegionInputs:
    """Load an original image and binary cloud mask from disk."""
    try:
        import cv2
    except ImportError as exc:
        raise MissingRegionExtractionError(
            "Loading cloud masks requires opencv-python."
        ) from exc

    image_path = Path(image_path)
    cloud_mask_path = Path(cloud_mask_path)

    if not image_path.is_file():
        raise MissingRegionExtractionError(f"Missing image: {image_path}")
    if not cloud_mask_path.is_file():
        raise MissingRegionExtractionError(f"Missing cloud mask: {cloud_mask_path}")

    try:
        loaded_image = load_sample_image(image_path)
    except ImageLoadError as exc:
        raise MissingRegionExtractionError(f"Invalid image file: {image_path}") from exc

    cloud_mask = cv2.imread(str(cloud_mask_path), cv2.IMREAD_GRAYSCALE)
    if cloud_mask is None:
        raise MissingRegionExtractionError(
            f"Invalid or corrupted cloud mask file: {cloud_mask_path}"
        )

    return MissingRegionInputs(image=loaded_image.array, cloud_mask=cloud_mask)


def extract_missing_regions(
    *,
    image: "object",
    cloud_mask: "object",
) -> MissingRegionExtractionResult:
    """Prepare reconstruction-ready missing-region artifacts from a cloud mask."""
    try:
        import numpy as np
    except ImportError as exc:
        raise MissingRegionExtractionError(
            "Missing-region extraction requires numpy."
        ) from exc

    image_array = np.asarray(image)
    binary_mask = _to_binary_mask(cloud_mask=cloud_mask, np=np)
    _validate_image_and_mask(image_array=image_array, binary_mask=binary_mask)

    try:
        region_result = extract_cloud_regions(
            image=image_array,
            cloud_mask=binary_mask,
        )
        masked_image = apply_cloud_mask(
            image=image_array,
            cloud_mask=binary_mask,
        )
        overlay_image = create_cloud_overlay(
            image=image_array,
            cloud_mask=binary_mask,
        )
    except (
        CloudRegionExtractionError,
        MaskApplicationError,
        VisualizationError,
    ) as exc:
        raise MissingRegionExtractionError(
            f"Could not extract missing regions: {exc}"
        ) from exc

    missing_pixel_mask = (binary_mask.astype("uint8") * 255)
    statistics = _build_statistics(
        region_result=region_result,
        pixel_count=int(binary_mask.size),
    )

    return MissingRegionExtractionResult(
        missing_pixel_mask=missing_pixel_mask,
        masked_image=masked_image,
        overlay_image=overlay_image,
        statistics=statistics,
        region_result=region_result,
    )


def _to_binary_mask(*, cloud_mask: "object", np: "object") -> "object":
    """Convert a numeric or boolean cloud mask into a 2D boolean mask."""
    mask_array = np.asarray(cloud_mask)

    if mask_array.ndim == 3 and mask_array.shape[-1] == 1:
        mask_array = mask_array[..., 0]

    if mask_array.ndim != 2:
        raise MissingRegionExtractionError(
            f"Expected a 2D binary cloud mask, got shape {mask_array.shape}."
        )

    if mask_array.size == 0:
        raise MissingRegionExtractionError("Cloud mask must not be empty.")

    if not np.issubdtype(mask_array.dtype, np.number) and mask_array.dtype != bool:
        raise MissingRegionExtractionError(
            f"Cloud mask dtype must be numeric or boolean, got {mask_array.dtype}."
        )

    return mask_array > 0


def _validate_image_and_mask(*, image_array: "object", binary_mask: "object") -> None:
    """Validate original image and binary mask compatibility."""
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise MissingRegionExtractionError(
            f"Expected an RGB image with shape (H, W, 3), got {image_array.shape}."
        )

    if image_array.shape[:2] != binary_mask.shape:
        raise MissingRegionExtractionError(
            "Image and cloud mask dimensions must match. "
            f"Image: {image_array.shape[:2]}, Mask: {binary_mask.shape}."
        )


def _build_statistics(
    *,
    region_result: CloudRegionExtractionResult,
    pixel_count: int,
) -> MissingRegionStatistics:
    """Build missing-region statistics from connected cloud regions."""
    areas = [region.area for region in region_result.regions]
    cloud_area = int(sum(areas))
    total_regions = len(areas)

    return MissingRegionStatistics(
        cloud_area=cloud_area,
        total_regions=total_regions,
        largest_region=max(areas, default=0),
        smallest_region=min(areas, default=0),
        average_region_size=float(cloud_area / total_regions)
        if total_regions
        else 0.0,
        cloud_percentage=(cloud_area / pixel_count * 100.0) if pixel_count else 0.0,
    )
