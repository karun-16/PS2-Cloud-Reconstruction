"""Project bootstrap verification for the PS2 cloud removal scaffold."""

from __future__ import annotations

from pathlib import Path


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


def main() -> None:
    """Run a lightweight project initialization check."""
    project_root = Path(__file__).resolve().parent
    verify_project_structure(project_root)
    print("PS2 Project Initialized Successfully")


if __name__ == "__main__":
    main()
