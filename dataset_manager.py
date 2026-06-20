"""Dataset validation and reporting utilities for the PS2 project.

This module intentionally does not perform preprocessing or model work. Its
job is to keep the hackathon dataset layout honest: folders should exist,
paired cloudy/cloudfree files should line up, and empty folders should produce
helpful feedback instead of runtime surprises later in the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


DATASET_DIRECTORIES: Mapping[str, str] = {
    "cloudy": "data/cloudy",
    "cloudfree": "data/cloudfree",
    "auxiliary": "data/auxiliary",
    "masks": "data/masks",
}

DATASET_LABELS: Mapping[str, str] = {
    "cloudy": "Cloudy Images",
    "cloudfree": "Cloudfree Images",
    "auxiliary": "Auxiliary Files",
    "masks": "Masks",
}

IGNORED_FILENAMES = frozenset({".gitkeep", ".gitignore", ".ds_store"})


@dataclass(frozen=True)
class FolderStats:
    """Summary of one dataset folder."""

    key: str
    label: str
    path: Path
    exists: bool
    files: tuple[Path, ...]
    errors: tuple[str, ...] = ()

    @property
    def count(self) -> int:
        """Return the number of usable files in this folder."""
        return len(self.files)

    @property
    def file_names(self) -> tuple[str, ...]:
        """Return file names only, sorted for stable pair matching."""
        return tuple(file_path.name for file_path in self.files)


@dataclass(frozen=True)
class DatasetReport:
    """Complete dataset health report."""

    project_root: Path
    folders: Mapping[str, FolderStats]
    missing_cloudfree: tuple[str, ...]
    missing_cloudy: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def missing_pairs_count(self) -> int:
        """Return the total number of unmatched cloudy/cloudfree files."""
        return len(self.missing_cloudfree) + len(self.missing_cloudy)

    @property
    def is_valid(self) -> bool:
        """Return True when the paired dataset is ready for downstream use."""
        required_folders_exist = all(stats.exists for stats in self.folders.values())
        has_cloudy_images = self.folders["cloudy"].count > 0
        has_cloudfree_images = self.folders["cloudfree"].count > 0

        return (
            required_folders_exist
            and has_cloudy_images
            and has_cloudfree_images
            and self.missing_pairs_count == 0
            and not self.errors
        )

    def to_text(self, max_missing_preview: int = 10) -> str:
        """Format a clean, human-readable dataset summary."""
        status = "VALID" if self.is_valid else "INVALID"

        lines = [
            "## PS2 Dataset Report",
            "",
            f"Cloudy Images    : {self.folders['cloudy'].count}",
            f"Cloudfree Images : {self.folders['cloudfree'].count}",
            f"Auxiliary Files  : {self.folders['auxiliary'].count}",
            f"Masks            : {self.folders['masks'].count}",
            f"Missing Pairs    : {self.missing_pairs_count}",
            f"Dataset Status   : {status}",
        ]

        issue_lines = self._format_issue_lines(max_missing_preview=max_missing_preview)
        if issue_lines:
            lines.extend(["", *issue_lines])

        lines.append("------------------------------")
        return "\n".join(lines)

    def _format_issue_lines(self, max_missing_preview: int) -> list[str]:
        """Return concise warnings and pair-mismatch details."""
        issue_lines: list[str] = []

        for warning in self.warnings:
            issue_lines.append(f"Warning: {warning}")

        for error in self.errors:
            issue_lines.append(f"Error: {error}")

        if self.missing_cloudfree:
            preview = _preview_names(self.missing_cloudfree, max_missing_preview)
            issue_lines.append(f"Missing cloudfree pair for: {preview}")

        if self.missing_cloudy:
            preview = _preview_names(self.missing_cloudy, max_missing_preview)
            issue_lines.append(f"Missing cloudy pair for: {preview}")

        return issue_lines


class DatasetManager:
    """Validate the PS2 dataset folders and paired image filenames."""

    def __init__(self, project_root: Path | str | None = None) -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parent).resolve()

    def check_dataset_folders(self) -> dict[str, bool]:
        """Check whether each required dataset folder exists."""
        return {
            key: (self.project_root / relative_path).is_dir()
            for key, relative_path in DATASET_DIRECTORIES.items()
        }

    def count_files(self) -> dict[str, int]:
        """Count usable files in each required dataset folder."""
        report = self.build_report()
        return {key: stats.count for key, stats in report.folders.items()}

    def match_filenames(self) -> dict[str, tuple[str, ...]]:
        """Match filenames between cloudy and cloudfree datasets."""
        report = self.build_report()
        cloudy_names = set(report.folders["cloudy"].file_names)
        cloudfree_names = set(report.folders["cloudfree"].file_names)
        matched = tuple(sorted(cloudy_names & cloudfree_names, key=str.casefold))

        return {
            "matched": matched,
            "missing_cloudfree": report.missing_cloudfree,
            "missing_cloudy": report.missing_cloudy,
        }

    def build_report(self) -> DatasetReport:
        """Build a full dataset report without printing it."""
        folders = {
            key: self._collect_folder_stats(key=key, relative_path=relative_path)
            for key, relative_path in DATASET_DIRECTORIES.items()
        }

        cloudy_names = set(folders["cloudy"].file_names)
        cloudfree_names = set(folders["cloudfree"].file_names)

        missing_cloudfree = tuple(sorted(cloudy_names - cloudfree_names, key=str.casefold))
        missing_cloudy = tuple(sorted(cloudfree_names - cloudy_names, key=str.casefold))
        errors = tuple(error for stats in folders.values() for error in stats.errors)
        warnings = self._build_warnings(folders, missing_cloudfree, missing_cloudy)

        return DatasetReport(
            project_root=self.project_root,
            folders=folders,
            missing_cloudfree=missing_cloudfree,
            missing_cloudy=missing_cloudy,
            warnings=warnings,
            errors=errors,
        )

    def print_summary(self) -> None:
        """Print the formatted dataset report."""
        print(self.build_report().to_text())

    def _collect_folder_stats(self, key: str, relative_path: str) -> FolderStats:
        """Collect file and error information for a dataset folder."""
        path = self.project_root / relative_path
        label = DATASET_LABELS[key]

        if not path.exists():
            return FolderStats(
                key=key,
                label=label,
                path=path,
                exists=False,
                files=(),
                errors=(),
            )

        if not path.is_dir():
            return FolderStats(
                key=key,
                label=label,
                path=path,
                exists=False,
                files=(),
                errors=(f"Expected a directory but found a file: {path}",),
            )

        try:
            files = tuple(
                sorted(
                    (
                        child
                        for child in path.iterdir()
                        if child.is_file() and not _is_ignored_file(child)
                    ),
                    key=lambda file_path: file_path.name.casefold(),
                )
            )
        except OSError as exc:
            return FolderStats(
                key=key,
                label=label,
                path=path,
                exists=True,
                files=(),
                errors=(f"Could not read {path}: {exc}",),
            )

        return FolderStats(
            key=key,
            label=label,
            path=path,
            exists=True,
            files=files,
            errors=(),
        )

    def _build_warnings(
        self,
        folders: Mapping[str, FolderStats],
        missing_cloudfree: tuple[str, ...],
        missing_cloudy: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Create friendly, actionable warnings for incomplete datasets."""
        warnings: list[str] = []

        missing_folders = [
            DATASET_DIRECTORIES[key] for key, stats in folders.items() if not stats.exists
        ]
        if missing_folders:
            warnings.append(f"Missing dataset folder(s): {', '.join(missing_folders)}.")

        cloudy_count = folders["cloudy"].count
        cloudfree_count = folders["cloudfree"].count

        if cloudy_count == 0 and cloudfree_count == 0:
            warnings.append(
                "Cloudy and cloudfree folders are empty. Add paired imagery when available."
            )
        elif cloudy_count == 0:
            warnings.append("Cloudy folder is empty. Add cloudy input images.")
        elif cloudfree_count == 0:
            warnings.append("Cloudfree folder is empty. Add matching target images.")

        if missing_cloudfree:
            warnings.append(
                f"{len(missing_cloudfree)} cloudy file(s) do not have cloudfree pairs."
            )

        if missing_cloudy:
            warnings.append(
                f"{len(missing_cloudy)} cloudfree file(s) do not have cloudy pairs."
            )

        return tuple(warnings)


def _is_ignored_file(path: Path) -> bool:
    """Return True for scaffold or OS placeholder files that are not dataset data."""
    return path.name.casefold() in IGNORED_FILENAMES or path.name.startswith(".")


def _preview_names(names: tuple[str, ...], max_items: int) -> str:
    """Return a compact preview of missing filenames."""
    preview = list(names[:max_items])
    remaining_count = len(names) - len(preview)

    if remaining_count > 0:
        preview.append(f"... and {remaining_count} more")

    return ", ".join(preview)


def main() -> None:
    """Allow this module to be run directly for a dataset report."""
    DatasetManager().print_summary()


if __name__ == "__main__":
    main()
