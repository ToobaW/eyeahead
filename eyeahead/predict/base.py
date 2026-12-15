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


@runtime_checkable
class StreamingPredictor(Predictor, Protocol):
    """A predictor that can also run over a whole track in one causal pass.

    `predict_track(track, horizons)[i, k]` must equal `predict(track[: i + 1], horizons[k])`:
    it only uses samples up to and including sample `i`. Running every prefix through `predict`
    is quadratic in the track length, so evaluation uses this method instead.
    """

    def predict_track(self, track: np.ndarray, horizons_ms: Sequence[int]) -> np.ndarray:
        """Predict ahead of every sample of `track`.

        Args:
            track: One track, shape (n_samples, 1 + n_dims).
            horizons_ms: Horizons to predict, in milliseconds.

        Returns:
            Predictions, shape (n_samples, len(horizons_ms), n_dims). Samples where the predictor
            has too little history are NaN.
        """
        ...


def predict_track(model: Predictor, track: np.ndarray, horizons_ms: Sequence[int]) -> np.ndarray:
    """Predict ahead of every sample of `track`, using `model.predict_track` when it exists.

    The fallback calls `model.predict` on every prefix, which is slow but correct.

    Returns:
        Predictions, shape (n_samples, len(horizons_ms), n_dims).
    """
    if isinstance(model, StreamingPredictor):
        return model.predict_track(track, horizons_ms)
    n, d = track.shape[0], track.shape[1] - 1
    out = np.full((n, len(horizons_ms), d), np.nan)
    for i in range(n):
        for k, h in enumerate(horizons_ms):
            out[i, k] = model.predict(track[: i + 1], h)
    return out
