"""Inference package for future cloud removal predictions."""

from .cloud_detector import (
    CloudDetectionConfig,
    CloudDetectionError,
    CloudDetectionResult,
    detect_cloud_mask,
)
from .cloud_region_extractor import (
    CloudRegion,
    CloudRegionExtractionError,
    CloudRegionExtractionResult,
    extract_cloud_regions,
)
from .mask_applier import MaskApplicationError, apply_cloud_mask
from .predictor import InferenceConfig, predict_placeholder

__all__ = [
    "CloudDetectionConfig",
    "CloudDetectionError",
    "CloudDetectionResult",
    "CloudRegion",
    "CloudRegionExtractionError",
    "CloudRegionExtractionResult",
    "InferenceConfig",
    "MaskApplicationError",
    "apply_cloud_mask",
    "detect_cloud_mask",
    "extract_cloud_regions",
    "predict_placeholder",
]
