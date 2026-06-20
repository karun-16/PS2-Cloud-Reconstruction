"""Model configuration placeholders.

Actual generative model architectures are intentionally not implemented in the
initial scaffold.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Configuration shared by future model implementations."""

    name: str = "cloud_removal_baseline"
    input_channels: int = 3
    output_channels: int = 3


def build_model_placeholder(config: ModelConfig) -> None:
    """Reserve the future model construction entry point."""
    raise NotImplementedError(
        f"Model '{config.name}' is not implemented yet. "
        "Add architecture code during the model development phase."
    )
