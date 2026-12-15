"""The interface every predictor implements."""

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Predictor(Protocol):
    """A model that predicts a track's position some milliseconds ahead.

    A track is an array of shape (n_samples, 1 + n_dims): the first column is the timestamp
    in integer milliseconds (`t_ms`), the rest are positions in millimetres or angles in
    radians, as the dataset loader documents.
    """

    def fit(self, tracks: Sequence[np.ndarray]) -> None:
        """Fit the predictor on training tracks. Stateless filters may do nothing."""
        ...

    def predict(self, history: np.ndarray, horizon_ms: int) -> np.ndarray:
        """Predict the position `horizon_ms` after the last sample of `history`.

        Args:
            history: Past samples of one track, shape (n_samples, 1 + n_dims).
            horizon_ms: How far ahead to predict, in milliseconds.

        Returns:
            The predicted position, shape (n_dims,).
        """
        ...
