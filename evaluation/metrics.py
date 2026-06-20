"""Evaluation metric placeholders."""

from __future__ import annotations

import numpy as np


def metric_placeholder(prediction: np.ndarray, target: np.ndarray) -> float:
    """Reserve the future metric API while validating compatible shapes."""
    if prediction.shape != target.shape:
        raise ValueError(
            "Prediction and target must have the same shape. "
            f"Got {prediction.shape} and {target.shape}."
        )
    raise NotImplementedError("Evaluation metrics are not implemented yet.")
