"""The no-prediction baseline: render for the last measured position."""

from collections.abc import Sequence

import numpy as np


class LastValue:
    """Predicts that the eye stays where it was last measured.

    This is what a display does with no prediction at all, so every other predictor is compared
    against it.
    """

    name = "last value (no prediction)"

    def fit(self, tracks: Sequence[np.ndarray]) -> None:
        """Nothing to fit."""

    def predict(self, history: np.ndarray, horizon_ms: int) -> np.ndarray:
        """Return the last measured position."""
        return history[-1, 1:].astype(np.float64)

    def predict_track(self, track: np.ndarray, horizons_ms: Sequence[int]) -> np.ndarray:
        """Repeat each sample's position for every horizon."""
        pos = track[:, 1:].astype(np.float64)
        return np.repeat(pos[:, None, :], len(horizons_ms), axis=1)
