"""Configuration architecture for the PS2 cloud-removal project.

The configuration layer is intentionally lightweight and explicit. It stores
project metadata, path definitions, image defaults, logging choices, and future
model placeholders without introducing preprocessing or AI-model behavior.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


DEFAULT_PROJECT_NAME = (
    "PS2: Generative AI Based Cloud Removal and Reconstruction from Satellite Imagery"
)
DEFAULT_VERSION = "0.1.0"


class ConfigurationError(RuntimeError):
    """Raised when configuration loading or folder setup fails."""


@dataclass(frozen=True)
class DatasetPaths:
    """Dataset folder locations used by the PS2 pipeline."""

    root: Path
    cloudy: Path
    cloudfree: Path
    auxiliary: Path
    masks: Path
    samples: Path

    @classmethod
    def from_project_root(cls, project_root: Path) -> "DatasetPaths":
        """Build dataset paths from the project root."""
        data_root = project_root / "data"
        return cls(
            root=data_root,
            cloudy=data_root / "cloudy",
            cloudfree=data_root / "cloudfree",
            auxiliary=data_root / "auxiliary",
            masks=data_root / "masks",
            samples=data_root / "samples",
        )

    def required_directories(self) -> tuple[Path, ...]:
        """Return all dataset directories that should exist."""
        return (
            self.root,
            self.cloudy,
            self.cloudfree,
            self.auxiliary,
            self.masks,
            self.samples,
        )


@dataclass(frozen=True)
class OutputPaths:
    """Output folder locations for generated artifacts."""

    root: Path
    masks: Path
    predictions: Path
    reports: Path
    checkpoints: Path
    logs: Path
    visualizations: Path

    @classmethod
    def from_project_root(cls, project_root: Path) -> "OutputPaths":
        """Build output paths from the project root."""
        outputs_root = project_root / "outputs"
        return cls(
            root=outputs_root,
            masks=outputs_root / "masks",
            predictions=outputs_root / "predictions",
            reports=outputs_root / "reports",
            checkpoints=outputs_root / "checkpoints",
            logs=outputs_root / "logs",
            visualizations=outputs_root / "visualizations",
        )

    def required_directories(self) -> tuple[Path, ...]:
        """Return all output directories that should exist."""
        return (
            self.root,
            self.masks,
            self.predictions,
            self.reports,
            self.checkpoints,
            self.logs,
            self.visualizations,
        )


@dataclass(frozen=True)
class ImageSettings:
    """Image handling defaults for future pipeline stages."""

    height: int = 256
    width: int = 256
    channels: int = 3
    bit_depth: str = "uint16"
    normalize_min: float = 0.0
    normalize_max: float = 1.0
    supported_extensions: tuple[str, ...] = (
        ".tif",
        ".tiff",
        ".png",
        ".jpg",
        ".jpeg",
    )

    def validate(self) -> tuple[str, ...]:
        """Return validation errors for image settings."""
        errors: list[str] = []

        if self.height <= 0 or self.width <= 0:
            errors.append("Image height and width must be positive.")
        if self.channels <= 0:
            errors.append("Image channels must be positive.")
        if self.normalize_min >= self.normalize_max:
            errors.append("Image normalization min must be lower than max.")
        if not self.supported_extensions:
            errors.append("At least one supported image extension is required.")

        return tuple(errors)


@dataclass(frozen=True)
class LoggingSettings:
    """Logging defaults for command-line and future app workflows."""

    level: str = "INFO"
    log_to_file: bool = True
    log_file_name: str = "ps2.log"
    format: str = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"

    def validate(self) -> tuple[str, ...]:
        """Return validation errors for logging settings."""
        allowed_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        errors: list[str] = []

        if self.level.upper() not in allowed_levels:
            errors.append(
                f"Logging level must be one of: {', '.join(sorted(allowed_levels))}."
            )
        if self.log_to_file and not self.log_file_name:
            errors.append("A log file name is required when file logging is enabled.")

        return tuple(errors)


@dataclass(frozen=True)
class ModelPlaceholderConfig:
    """Future model metadata without implementing model logic."""

    name: str = "cloud-removal-generator-placeholder"
    architecture: str = "TBD"
    input_channels: int = 3
    output_channels: int = 3
    checkpoint_path: Path | None = None
    status: str = "PLACEHOLDER_ONLY"

    @property
    def is_implemented(self) -> bool:
        """Return False until a real model architecture is added."""
        return False


@dataclass(frozen=True)
class ConfigurationStatus:
    """Result of validating configured folders and settings."""

    is_valid: bool
    missing_directories: tuple[Path, ...] = ()
    created_directories: tuple[Path, ...] = ()
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class PS2Config:
    """Top-level project configuration."""

    project_name: str
    version: str
    project_root: Path
    dataset_paths: DatasetPaths
    output_paths: OutputPaths
    image_settings: ImageSettings = field(default_factory=ImageSettings)
    logging_settings: LoggingSettings = field(default_factory=LoggingSettings)
    model_placeholder: ModelPlaceholderConfig = field(
        default_factory=ModelPlaceholderConfig
    )
    scaffold_directories: tuple[Path, ...] = ()

    @classmethod
    def from_project_root(
        cls,
        project_root: Path | str,
        project_name: str = DEFAULT_PROJECT_NAME,
        version: str = DEFAULT_VERSION,
    ) -> "PS2Config":
        """Create a complete configuration object from a project root."""
        resolved_root = Path(project_root).resolve()
        return cls(
            project_name=project_name,
            version=version,
            project_root=resolved_root,
            dataset_paths=DatasetPaths.from_project_root(resolved_root),
            output_paths=OutputPaths.from_project_root(resolved_root),
            scaffold_directories=_default_scaffold_directories(resolved_root),
        )

    @property
    def log_file_path(self) -> Path:
        """Return the full configured log file path."""
        return self.output_paths.logs / self.logging_settings.log_file_name

    def required_directories(self) -> tuple[Path, ...]:
        """Return every directory the configuration expects to exist."""
        return _unique_paths(
            (
                self.project_root,
                *self.scaffold_directories,
                *self.dataset_paths.required_directories(),
                *self.output_paths.required_directories(),
            )
        )

    def ensure_directories(self) -> tuple[Path, ...]:
        """Create configured folders if they are missing."""
        created_directories: list[Path] = []

        for directory in self.required_directories():
            try:
                if directory.exists() and not directory.is_dir():
                    raise ConfigurationError(
                        f"Expected a directory but found a file: {directory}"
                    )
                if not directory.exists():
                    directory.mkdir(parents=True, exist_ok=True)
                    created_directories.append(directory)
            except OSError as exc:
                raise ConfigurationError(
                    f"Could not create directory {directory}: {exc}"
                ) from exc

        return tuple(created_directories)

    def verify(self, created_directories: Iterable[Path] = ()) -> ConfigurationStatus:
        """Validate configured folders and settings."""
        missing_directories = tuple(
            directory
            for directory in self.required_directories()
            if not directory.is_dir()
        )
        errors = (
            *self.image_settings.validate(),
            *self.logging_settings.validate(),
        )
        warnings = self._build_warnings()

        return ConfigurationStatus(
            is_valid=not missing_directories and not errors,
            missing_directories=missing_directories,
            created_directories=tuple(created_directories),
            errors=errors,
            warnings=warnings,
        )

    def project_info_text(self) -> str:
        """Format project metadata for console output."""
        return "\n".join(
            [
                "## PS2 Project Info",
                "",
                f"Project Name : {self.project_name}",
                f"Version      : {self.version}",
                f"Project Root : {self.project_root}",
            ]
        )

    def status_text(self, status: ConfigurationStatus) -> str:
        """Format configuration validation status for console output."""
        status_label = "VALID" if status.is_valid else "INVALID"
        dataset_status = self._directory_group_status(
            self.dataset_paths.required_directories()
        )
        output_status = self._directory_group_status(
            self.output_paths.required_directories()
        )

        lines = [
            "## PS2 Configuration Status",
            "",
            f"Configuration Status : {status_label}",
            f"Created Folders      : {len(status.created_directories)}",
            f"Dataset Paths        : {dataset_status}",
            f"Output Paths         : {output_status}",
            f"Image Size           : "
            f"{self.image_settings.height} x {self.image_settings.width}",
            f"Image Channels       : {self.image_settings.channels}",
            f"Logging Level        : {self.logging_settings.level.upper()}",
            f"Log File             : {self.log_file_path}",
            f"Model Placeholder    : {self.model_placeholder.status}",
        ]

        for warning in status.warnings:
            lines.append(f"Warning              : {warning}")
        for error in status.errors:
            lines.append(f"Error                : {error}")
        for directory in status.missing_directories:
            lines.append(f"Missing Folder       : {directory}")

        lines.append("------------------------------")
        return "\n".join(lines)

    def _build_warnings(self) -> tuple[str, ...]:
        """Return non-blocking configuration notes."""
        warnings: list[str] = []

        if not self.model_placeholder.is_implemented:
            warnings.append("Model settings are placeholders for future implementation.")

        return tuple(warnings)

    @staticmethod
    def _directory_group_status(directories: Iterable[Path]) -> str:
        """Return a concise status for a group of directories."""
        return "OK" if all(directory.is_dir() for directory in directories) else "MISSING"


def load_config(project_root: Path | str | None = None) -> PS2Config:
    """Load the default PS2 configuration."""
    root = (
        Path(project_root).resolve()
        if project_root
        else Path(__file__).resolve().parents[1]
    )
    return PS2Config.from_project_root(root)


def _default_scaffold_directories(project_root: Path) -> tuple[Path, ...]:
    """Return non-data project folders that should exist."""
    return tuple(
        project_root / directory
        for directory in (
            "models",
            "preprocessing",
            "training",
            "inference",
            "evaluation",
            "app",
            "outputs",
            "notebooks",
            "utils",
            "config",
            "tests",
        )
    )


def _unique_paths(paths: Iterable[Path]) -> tuple[Path, ...]:
    """Return paths in insertion order with duplicates removed."""
    unique: list[Path] = []
    seen: set[Path] = set()

    for path in paths:
        resolved_path = path.resolve()
        if resolved_path not in seen:
            seen.add(resolved_path)
            unique.append(resolved_path)

    return tuple(unique)
