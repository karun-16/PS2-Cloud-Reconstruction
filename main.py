"""Project bootstrap verification for the PS2 cloud removal scaffold."""

from __future__ import annotations

from pathlib import Path

from config import ConfigurationError, load_config
from pipeline import PipelineError, run_cloud_detection_pipeline


REQUIRED_DIRECTORIES = (
    "data/cloudy",
    "data/cloudfree",
    "data/auxiliary",
    "data/masks",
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

REQUIRED_FILES = (
    "requirements.txt",
    "README.md",
    "main.py",
    "dataset_manager.py",
    "config/config.py",
    "pipeline.py",
)


def verify_project_structure(project_root: Path) -> None:
    """Validate that all required scaffold directories and files exist."""
    missing_directories = [
        directory
        for directory in REQUIRED_DIRECTORIES
        if not (project_root / directory).is_dir()
    ]
    missing_files = [
        file_path
        for file_path in REQUIRED_FILES
        if not (project_root / file_path).is_file()
    ]

    if missing_directories or missing_files:
        details = []
        if missing_directories:
            details.append(f"Missing directories: {', '.join(missing_directories)}")
        if missing_files:
            details.append(f"Missing files: {', '.join(missing_files)}")
        raise FileNotFoundError("; ".join(details))


def main() -> int:
    """Run the PS2 cloud-detection integration pipeline."""
    project_root = Path(__file__).resolve().parent

    try:
        configuration = load_config(project_root)
        created_directories = configuration.ensure_directories()
        configuration_status = configuration.verify(created_directories)
        if not configuration_status.is_valid:
            errors = "; ".join(configuration_status.errors)
            raise ConfigurationError(errors or "Configuration is invalid.")
        verify_project_structure(project_root)
    except (ConfigurationError, FileNotFoundError) as exc:
        print(_format_failure(f"Initialization failed: {exc}"))
        return 1

    try:
        pipeline_result = run_cloud_detection_pipeline(configuration)
    except PipelineError as exc:
        print(_format_failure(str(exc)))
        return 1

    print(pipeline_result.to_text())
    return 0 if pipeline_result.completed else 1


def _format_failure(message: str) -> str:
    """Format a graceful top-level pipeline failure message."""
    separator = "==============================="
    return "\n".join(
        [
            separator,
            "PS2 Cloud Reconstruction",
            "========================",
            "",
            "Pipeline Failed",
            "",
            f"Error: {message}",
            "",
            separator,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
