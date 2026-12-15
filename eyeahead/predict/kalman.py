"""Constant-velocity Kalman filter predictor.

Each axis is modelled as position plus velocity, driven by white-noise acceleration. Between
samples the filter propagates over the actual time step, so uneven sampling is handled exactly.
The prediction `horizon_ms` ahead is the filtered position plus filtered velocity times the
horizon.
"""

from collections.abc import Sequence

import numpy as np

from eyeahead.predict.tuning import grid_search, subsample_tracks

#: Candidate values searched by `fit` (see docs/decisions.md for why these ranges).
DEFAULT_GRID = {
    "accel_psd": [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7],
    "meas_var_mm2": [1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0],
}


class ConstantVelocityKalman:
    """Constant-velocity Kalman filter, one independent filter per axis.

    Args:
        accel_psd: Power spectral density of the acceleration noise, in mm^2/s^3. Larger values
            let the velocity estimate change faster.
        meas_var_mm2: Measurement noise variance, in mm^2. Larger values smooth more.
        init_vel_std_mm_s: Standard deviation of the initial velocity guess, in mm/s.
        fit_horizons_ms: Horizons whose mean error `fit` minimises.
        fit_max_samples: Size of the training subsample `fit` tunes on.
        seed: Seed for the tuning subsample.
    """

    name = "constant-velocity Kalman"

    def __init__(
        self,
        accel_psd: float = 1e5,
        meas_var_mm2: float = 1.0,
        init_vel_std_mm_s: float = 500.0,
        fit_horizons_ms: Sequence[int] = (20, 40, 60),
        fit_max_samples: int = 100_000,
        seed: int = 0,
    ) -> None:
        self.accel_psd = accel_psd
        self.meas_var_mm2 = meas_var_mm2
        self.init_vel_std_mm_s = init_vel_std_mm_s
        self.fit_horizons_ms = tuple(fit_horizons_ms)
        self.fit_max_samples = fit_max_samples
        self.seed = seed
        self.tuning_results: list = []

    def fit(self, tracks: Sequence[np.ndarray]) -> None:
        """Tune `accel_psd` and `meas_var_mm2` by grid search on a subsample of `tracks`."""
        sub = subsample_tracks(tracks, self.fit_max_samples, self.seed)
        best, _, self.tuning_results = grid_search(
            lambda **p: ConstantVelocityKalman(init_vel_std_mm_s=self.init_vel_std_mm_s, **p),
            DEFAULT_GRID,
            sub,
            self.fit_horizons_ms,
        )
        self.accel_psd = best["accel_psd"]
        self.meas_var_mm2 = best["meas_var_mm2"]

    def filter(self, track: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the filter causally over a track.

        Returns:
            `(pos_mm, vel_mm_s)`, each shape (n, d): the filtered state after each sample.
        """
        t_s = track[:, 0].astype(np.float64) / 1000.0
        z = track[:, 1:].astype(np.float64)
        n, d = z.shape
        q, r = self.accel_psd, self.meas_var_mm2
        pos_out, vel_out = np.empty((n, d)), np.empty((n, d))
        x, v = z[0].copy(), np.zeros(d)
        # The covariance is the same for every axis (same parameters, same sample times), so
        # one 2x2 matrix [[p00, p01], [p01, p11]] serves all axes.
        p00, p01, p11 = r, 0.0, self.init_vel_std_mm_s**2
        pos_out[0], vel_out[0] = x, v
        for i in range(1, n):
            dt = t_s[i] - t_s[i - 1]
            x = x + v * dt
            p00 = p00 + 2 * dt * p01 + dt * dt * p11 + q * dt**3 / 3
            p01 = p01 + dt * p11 + q * dt**2 / 2
            p11 = p11 + q * dt
            s = p00 + r
            k0, k1 = p00 / s, p01 / s
            innov = z[i] - x
            x = x + k0 * innov
            v = v + k1 * innov
            p00, p01, p11 = (1 - k0) * p00, (1 - k0) * p01, p11 - k1 * p01
            pos_out[i], vel_out[i] = x, v
        return pos_out, vel_out

    def predict_track(self, track: np.ndarray, horizons_ms: Sequence[int]) -> np.ndarray:
        """Extrapolate the filtered state of every sample to every horizon."""
        pos, vel = self.filter(track)
        h_s = np.asarray(horizons_ms, dtype=np.float64) / 1000.0
        return pos[:, None, :] + vel[:, None, :] * h_s[None, :, None]

    def predict(self, history: np.ndarray, horizon_ms: int) -> np.ndarray:
        """Predict `horizon_ms` past the last sample of `history`."""
        return self.predict_track(history, [horizon_ms])[-1, 0]
