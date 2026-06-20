"""High-level PS2 pipeline integration.

The pipeline currently performs a first-pass cloud-mask workflow only:
configuration, dataset verification, sample image loading, cloud detection,
mask/report saving, and coverage reporting. Reconstruction is intentionally
not implemented yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from config import PS2Config
from inference.cloud_detector import (
    CloudDetectionConfig,
    CloudDetectionError,
    CloudDetectionResult,
    detect_cloud_mask,
)
from inference.cloud_region_extractor import (
    CloudRegionExtractionError,
    CloudRegionExtractionResult,
    extract_cloud_regions,
)
from inference.mask_applier import MaskApplicationError, apply_cloud_mask
from preprocessing.image_io import ImageLoadError, LoadedImage, load_sample_image
from utils.output_writer import (
    OutputWriteError,
    PipelineOutputPaths,
    save_cloud_detection_outputs,
    save_cloud_region_outputs,
)


class PipelineError(RuntimeError):
    """Raised when the integrated pipeline fails unexpectedly."""


@dataclass(frozen=True)
class SamplePipelineResult:
    """Result of processing one sample image."""

    sample_image_path: Path
    loaded_image: LoadedImage
    detection_result: CloudDetectionResult
    region_result: CloudRegionExtractionResult
    output_paths: PipelineOutputPaths


@dataclass(frozen=True)
class PipelineResult:
    """Result of one integrated pipeline run over sample images."""

    status: str
    message: str
    sample_results: tuple[SamplePipelineResult, ...] = ()
    reconstruction_status: str = "NOT_RUN"

    @property
    def completed(self) -> bool:
        """Return True when the cloud-detection stage completed."""
        return self.status == "COMPLETED"

    @property
    def sample_image_path(self) -> Path | None:
        """Return the first processed sample path for backward compatibility."""
        return self.sample_results[0].sample_image_path if self.sample_results else None

    @property
    def loaded_image(self) -> LoadedImage | None:
        """Return the first loaded image for backward compatibility."""
        return self.sample_results[0].loaded_image if self.sample_results else None

    @property
    def detection_result(self) -> CloudDetectionResult | None:
        """Return the first detection result for backward compatibility."""
        return self.sample_results[0].detection_result if self.sample_results else None

    @property
    def region_result(self) -> CloudRegionExtractionResult | None:
        """Return the first region extraction result for convenience."""
        return self.sample_results[0].region_result if self.sample_results else None

    @property
    def output_paths(self) -> PipelineOutputPaths | None:
        """Return the first output paths object for backward compatibility."""
        return self.sample_results[0].output_paths if self.sample_results else None

    def to_text(self) -> str:
        """Format the requested cloud-reconstruction pipeline summary."""
        separator = "==============================="
        lines = [
            separator,
            "PS2 Cloud Reconstruction",
            "========================",
            "",
        ]

        if not self.completed:
            lines.extend(
                [
                    "Pipeline Failed",
                    "",
                    f"Error: {self.message}",
                    "",
                    separator,
                ]
            )
            return "\n".join(lines)

        if not self.sample_results:
            lines.extend(
                [
                    "Pipeline Failed",
                    "",
                    "Error: Pipeline completed without all expected outputs.",
                    "",
                    separator,
                ]
            )
            return "\n".join(lines)

        for index, sample_result in enumerate(self.sample_results):
            output_paths = sample_result.output_paths
            region_result = sample_result.region_result
            lines.extend(
                [
                    "Sample Image Loaded",
                    "",
                    f"Filename: {sample_result.sample_image_path.name}",
                    f"Width: {sample_result.loaded_image.width}",
                    f"Height: {sample_result.loaded_image.height}",
                    "",
                    "Cloud Detection Completed",
                    "",
                    "Cloud Region Extraction Completed",
                    "",
                    f"Cloud Regions Detected: {region_result.total_regions}",
                    f"Largest Region: {region_result.largest_region} pixels",
                    "Average Region Size: "
                    f"{region_result.average_region_size:.2f} pixels",
                    "",
                    "Applying Cloud Mask...",
                    "Masked Image Generated.",
                    "",
                    "Cloud Coverage: "
                    f"{sample_result.detection_result.cloud_coverage_percent:.2f}%",
                    "",
                    f"Output Saved: {output_paths.cloud_mask_path}",
                    f"Masked Image Saved: {output_paths.masked_image_path}",
                    "Region Visualization Saved: "
                    f"{output_paths.region_visualization_path}",
                    f"Metadata Saved: {output_paths.region_metadata_path}",
                    "",
                ]
            )

            if index < len(self.sample_results) - 1:
                lines.append("")

        lines.extend(["Pipeline Successful", "", separator])
        return "\n".join(lines)


def run_cloud_detection_pipeline(
    config: PS2Config,
) -> PipelineResult:
    """Run cloud detection and cloud-region extraction for all sample images."""
    samples_dir = config.dataset_paths.samples
    sample_image_paths = find_supported_images(
        samples_dir=samples_dir,
        supported_extensions=config.image_settings.supported_extensions,
    )

    if not sample_image_paths:
        return PipelineResult(
            status="FAILED",
            message=(
                "No supported sample image found in data/samples/. "
                "Supported formats: .png, .jpg, .jpeg, .tif, .tiff."
            ),
        )

    sample_results: list[SamplePipelineResult] = []

    for sample_image_path in sample_image_paths:
        try:
            loaded_image = load_sample_image(sample_image_path)
            detection_result = detect_cloud_mask(
                loaded_image.array,
                CloudDetectionConfig(),
            )
            region_result = extract_cloud_regions(
                image=loaded_image.array,
                cloud_mask=detection_result.mask,
            )
            masked_image = apply_cloud_mask(
                image=loaded_image.array,
                cloud_mask=detection_result.mask,
            )
            output_paths = save_cloud_detection_outputs(
                mask=detection_result.mask,
                source_image_path=sample_image_path,
                output_mask_dir=config.output_paths.root,
                report_dir=config.output_paths.reports,
                cloud_coverage_percent=detection_result.cloud_coverage_percent,
                masked_image=masked_image,
                output_masked_dir=config.output_paths.root,
            )
            output_paths = save_cloud_region_outputs(
                region_visualization=region_result.visualization,
                region_metadata=region_result.to_json_dict(),
                source_image_path=sample_image_path,
                output_dir=config.output_paths.root,
                report_dir=config.output_paths.reports,
                existing_paths=output_paths,
            )
        except (
            ImageLoadError,
            CloudDetectionError,
            CloudRegionExtractionError,
            MaskApplicationError,
            OutputWriteError,
        ) as exc:
            raise PipelineError(
                f"Cloud-region extraction failed for {sample_image_path.name}: {exc}"
            ) from exc

        sample_results.append(
            SamplePipelineResult(
                sample_image_path=sample_image_path,
                loaded_image=loaded_image,
                detection_result=detection_result,
                region_result=region_result,
                output_paths=output_paths,
            )
        )

    return PipelineResult(
        status="COMPLETED",
        message=f"Processed {len(sample_results)} sample image(s).",
        sample_results=tuple(sample_results),
    )


def find_supported_images(
    *,
    samples_dir: Path,
    supported_extensions: tuple[str, ...],
) -> tuple[Path, ...]:
    """Return all supported images from the samples directory."""
    if not samples_dir.is_dir():
        return ()

    supported = {extension.casefold() for extension in supported_extensions}
    supported_images: list[Path] = []

    for candidate in sorted(samples_dir.iterdir(), key=lambda path: path.name.casefold()):
        if candidate.suffix.casefold() in supported and candidate.is_file():
            supported_images.append(candidate)

    return tuple(supported_images)


def find_first_supported_image(
    *,
    samples_dir: Path,
    supported_extensions: tuple[str, ...],
) -> Path | None:
    """Return the first supported image from the samples directory."""
    supported_images = find_supported_images(
        samples_dir=samples_dir,
        supported_extensions=supported_extensions,
    )

    return supported_images[0] if supported_images else None
