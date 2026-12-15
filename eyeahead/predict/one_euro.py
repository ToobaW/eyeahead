"""One Euro filter predictor (Casiez, Roussel and Vogel, CHI 2012).

The One Euro filter is a low-pass filter whose cutoff rises with speed: heavy smoothing when
the eye is still (less jitter), light smoothing when it moves (less lag). It also keeps a
low-passed derivative, which this predictor uses to extrapolate `horizon_ms` ahead.
"""

from collections.abc import Sequence

import numpy as np

from eyeahead.predict.tuning import grid_search, subsample_tracks

#: Candidate values searched by `fit`.
DEFAULT_GRID = {
    "min_cutoff_hz": [0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
    "beta": [0.0, 0.003, 0.03, 0.3, 3.0],
    "d_cutoff_hz": [1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0],
}


def _alpha(cutoff_hz: np.ndarray | float, dt_s: float) -> np.ndarray | float:
    """Smoothing factor of a first-order low-pass filter for this cutoff and time step."""
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt_s)


class OneEuro:
    """One Euro filter per axis, extrapolated with its filtered derivative.

    Args:
        min_cutoff_hz: Cutoff when the eye is still. Lower means smoother but laggier.
        beta: How fast the cutoff rises with speed, in 1/mm (speed is in mm/s).
        d_cutoff_hz: Cutoff of the derivative's own low-pass filter.
        fit_horizons_ms: Horizons whose mean error `fit` minimises.
        fit_max_samples: Size of the training subsample `fit` tunes on.
        seed: Seed for the tuning subsample.
    """

    name = "One Euro"

    def __init__(
        self,
        min_cutoff_hz: float = 1.0,
        beta: float = 0.01,
        d_cutoff_hz: float = 1.0,
        fit_horizons_ms: Sequence[int] = (20, 40, 60),
        fit_max_samples: int = 100_000,
        seed: int = 0,
    ) -> None:
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.d_cutoff_hz = d_cutoff_hz
        self.fit_horizons_ms = tuple(fit_horizons_ms)
        self.fit_max_samples = fit_max_samples
        self.seed = seed
        self.tuning_results: list = []

    def fit(self, tracks: Sequence[np.ndarray]) -> None:
        """Tune the three filter parameters by grid search on a subsample of `tracks`."""
        sub = subsample_tracks(tracks, self.fit_max_samples, self.seed)
        best, _, self.tuning_results = grid_search(OneEuro, DEFAULT_GRID, sub, self.fit_horizons_ms)
        self.min_cutoff_hz = best["min_cutoff_hz"]
        self.beta = best["beta"]
        self.d_cutoff_hz = best["d_cutoff_hz"]

    def filter(self, track: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the filter causally over a track.

        Returns:
            `(pos_mm, vel_mm_s)`, each shape (n, d): filtered position and derivative.
        """
        t_s = track[:, 0].astype(np.float64) / 1000.0
        z = track[:, 1:].astype(np.float64)
        n, d = z.shape
        pos_out, vel_out = np.empty((n, d)), np.empty((n, d))
        x, dx = z[0].copy(), np.zeros(d)
        pos_out[0], vel_out[0] = x, dx
        a_d_cache: dict[float, float] = {}
        for i in range(1, n):
            dt = t_s[i] - t_s[i - 1]
            a_d = a_d_cache.get(dt)
            if a_d is None:
                a_d = a_d_cache[dt] = _alpha(self.d_cutoff_hz, dt)
            # Derivative of the raw signal, as in the paper (see docs/decisions.md): using the
            # previous *filtered* value instead biases the derivative upward on steady motion.
            raw_dx = (z[i] - z[i - 1]) / dt
            dx = dx + a_d * (raw_dx - dx)
            cutoff = self.min_cutoff_hz + self.beta * np.abs(dx)
            x = x + _alpha(cutoff, dt) * (z[i] - x)
            pos_out[i], vel_out[i] = x, dx
        return pos_out, vel_out

    def predict_track(self, track: np.ndarray, horizons_ms: Sequence[int]) -> np.ndarray:
        """Extrapolate the filtered position of every sample with its filtered derivative."""
        pos, vel = self.filter(track)
        h_s = np.asarray(horizons_ms, dtype=np.float64) / 1000.0
        return pos[:, None, :] + vel[:, None, :] * h_s[None, :, None]

    def predict(self, history: np.ndarray, horizon_ms: int) -> np.ndarray:
        """Predict `horizon_ms` past the last sample of `history`."""
        return self.predict_track(history, [horizon_ms])[-1, 0]
