"""Dataset metadata helpers for cloud removal experiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CloudRemovalSample:
    """Paths associated with one cloudy/cloud-free training sample."""

    cloudy_path: Path
    cloudfree_path: Path | None = None
    mask_path: Path | None = None
    auxiliary_path: Path | None = None

    def missing_paths(self) -> list[Path]:
        """Return sample paths that are configured but missing on disk."""
        paths = [
            self.cloudy_path,
            self.cloudfree_path,
            self.mask_path,
            self.auxiliary_path,
        ]
        return [path for path in paths if path is not None and not path.exists()]
