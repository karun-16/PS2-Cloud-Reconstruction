"""Inference entry points for future reconstruction workflows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class InferenceConfig:
    """Minimal inference configuration placeholder."""

    checkpoint_path: Path | None = None
    output_dir: Path = Path("outputs")


def predict_placeholder(config: InferenceConfig) -> None:
    """Reserve the future prediction pipeline entry point."""
    raise NotImplementedError(
        "Inference is not implemented yet. "
        f"Configured output directory: {config.output_dir}"
    )
