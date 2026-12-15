"""Synthetic eye-position tracks for tests and quick sanity checks.

These are not a model of real head motion. They mix smooth pursuit-like drift with sudden
saccade-like shifts and sensor noise, on uneven timestamps like the VR dataset's.
"""

import numpy as np


def synthetic_track(
    duration_ms: int = 5000,
    mean_dt_ms: float = 8.3,
    noise_mm: float = 0.2,
    n_dims: int = 3,
    seed: int = 0,
) -> np.ndarray:
    """Generate one synthetic track.

    Args:
        duration_ms: Track length.
        mean_dt_ms: Mean sampling interval; actual intervals vary by about +-1 ms.
        noise_mm: Standard deviation of additive measurement noise.
        n_dims: Number of position axes.
        seed: Random seed.

    Returns:
        Track of shape (n, 1 + n_dims): integer `t_ms`, then positions in millimetres.
    """
    rng = np.random.default_rng(seed)
    n = int(duration_ms / mean_dt_ms)
    dt = np.clip(rng.normal(mean_dt_ms, 1.0, n), 5.0, None)
    t_ms = np.round(np.cumsum(dt) - dt[0]).astype(np.int64)
    t_ms = np.unique(t_ms)
    t_s = t_ms / 1000.0
    pos = np.zeros((len(t_ms), n_dims))
    for j in range(n_dims):
        freqs = rng.uniform(0.1, 1.5, 3)
        amps = rng.uniform(5.0, 30.0, 3)
        phases = rng.uniform(0, 2 * np.pi, 3)
        pos[:, j] = (amps * np.sin(2 * np.pi * freqs * t_s[:, None] + phases)).sum(axis=1)
        # Saccade-like shifts: a few quick (about 60 ms) moves to a new offset.
        for t0 in rng.uniform(0, t_s[-1], 3):
            pos[:, j] += rng.uniform(-15, 15) / (1 + np.exp(-(t_s - t0) / 0.012))
    pos += rng.normal(0.0, noise_mm, pos.shape)
    return np.column_stack([t_ms, pos])


def synthetic_tracks(n: int = 8, seed: int = 0, **kwargs: float) -> list[np.ndarray]:
    """Generate `n` independent synthetic tracks with seeds derived from `seed`."""
    return [synthetic_track(seed=seed * 1000 + i, **kwargs) for i in range(n)]
