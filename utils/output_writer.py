"""Output writing helpers for the PS2 pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class OutputWriteError(RuntimeError):
    """Raised when a pipeline artifact cannot be written."""


@dataclass(frozen=True)
class PipelineOutputPaths:
    """Paths written by a cloud-detection pipeline run."""

    cloud_mask_path: Path
    report_path: Path
    masked_image_path: Path | None = None
    region_visualization_path: Path | None = None
    region_metadata_path: Path | None = None


def save_cloud_detection_outputs(
    *,
    mask: "object",
    source_image_path: Path,
    output_mask_dir: Path,
    report_dir: Path,
    cloud_coverage_percent: float,
    masked_image: "object | None" = None,
    output_masked_dir: Path | None = None,
) -> PipelineOutputPaths:
    """Save cloud-detection artifacts and a small JSON report."""
    output_mask_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    stem = source_image_path.stem
    mask_path = output_mask_dir / f"{stem}_cloud_mask.png"
    report_path = report_dir / f"{stem}_cloud_report.json"
    masked_image_path = None

    _save_mask_png(mask=mask, output_path=mask_path)

    if masked_image is not None:
        masked_dir = output_masked_dir or output_mask_dir
        masked_dir.mkdir(parents=True, exist_ok=True)
        masked_image_path = masked_dir / f"{stem}_masked.png"
        _save_rgb_image(image=masked_image, output_path=masked_image_path)

    report_payload: dict[str, Any] = {
        "source_image": str(source_image_path),
        "cloud_mask": str(mask_path),
        "cloud_coverage_percent": round(cloud_coverage_percent, 4),
        "reconstruction_status": "NOT_RUN",
    }

    if masked_image_path is not None:
        report_payload["masked_image"] = str(masked_image_path)

    _save_json_report(
        output_path=report_path,
        payload=report_payload,
    )

    return PipelineOutputPaths(
        cloud_mask_path=mask_path,
        report_path=report_path,
        masked_image_path=masked_image_path,
    )


def save_cloud_region_outputs(
    *,
    region_visualization: "object",
    region_metadata: dict[str, Any],
    source_image_path: Path,
    output_dir: Path,
    report_dir: Path,
    existing_paths: PipelineOutputPaths,
) -> PipelineOutputPaths:
    """Save cloud-region visualization and metadata JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    stem = source_image_path.stem
    visualization_path = output_dir / f"{stem}_cloud_regions.png"
    metadata_path = report_dir / f"{stem}_cloud_regions.json"

    _save_rgb_image(image=region_visualization, output_path=visualization_path)
    _save_json_report(output_path=metadata_path, payload=region_metadata)

    return PipelineOutputPaths(
        cloud_mask_path=existing_paths.cloud_mask_path,
        report_path=existing_paths.report_path,
        masked_image_path=existing_paths.masked_image_path,
        region_visualization_path=visualization_path,
        region_metadata_path=metadata_path,
    )


def _save_mask_png(mask: "object", output_path: Path) -> None:
    """Save a boolean cloud mask as a white-on-black PNG."""
    try:
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise OutputWriteError(
            "Saving mask outputs requires numpy and pillow. Install project requirements."
        ) from exc

    try:
        mask_array = np.asarray(mask).astype("uint8") * 255
        Image.fromarray(mask_array).save(output_path)
    except OSError as exc:
        raise OutputWriteError(f"Could not save cloud mask {output_path}: {exc}") from exc


def _save_json_report(output_path: Path, payload: dict[str, Any]) -> None:
    """Save structured pipeline metadata as JSON."""
    try:
        output_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    except OSError as exc:
        raise OutputWriteError(f"Could not save report {output_path}: {exc}") from exc


def _save_rgb_image(image: "object", output_path: Path) -> None:
    """Save an RGB image using OpenCV."""
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise OutputWriteError(
            "Saving masked images requires opencv-python and numpy."
        ) from exc

    image_array = np.asarray(image)
    if image_array.ndim != 3 or image_array.shape[-1] != 3:
        raise OutputWriteError(
            f"Expected an RGB image with shape (H, W, 3), got {image_array.shape}."
        )

    try:
        output_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        saved = cv2.imwrite(str(output_path), output_array)
    except cv2.error as exc:
        raise OutputWriteError(
            f"Could not save masked image {output_path}: {exc}"
        ) from exc

    if not saved:
        raise OutputWriteError(f"Could not save masked image {output_path}.")
