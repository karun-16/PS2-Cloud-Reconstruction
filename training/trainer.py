"""Training entry points.

The training loop will be implemented after the dataset and model architecture
are finalized.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    """Minimal training configuration placeholder."""

    experiment_name: str = "ps2_cloud_removal"
    epochs: int = 0
    batch_size: int = 1


def train_placeholder(config: TrainingConfig) -> None:
    """Reserve the future training pipeline entry point."""
    raise NotImplementedError(
        f"Training for experiment '{config.experiment_name}' is not implemented yet."
    )
