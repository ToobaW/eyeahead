"""Evaluation metrics: error at horizon, jitter and added lag.

All metrics compare a predictor's output ahead of each sample with the true position at that
future time, which is linearly interpolated from the recorded track.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from eyeahead.predict.base import Predictor, predict_track

#: The first this many milliseconds of each track are not scored, so every predictor (including
#: the learned one, which needs a window of history) is scored on exactly the same samples.
WARMUP_MS = 200


def truth_at(track: np.ndarray, t_query_ms: np.ndarray) -> np.ndarray:
    """Linearly interpolate a track's position at the query times.

    Args:
        track: Shape (n, 1 + d).
        t_query_ms: Query times, any shape (m,). Must lie within the track's time span.

    Returns:
        Positions, shape (m, d).
    """
    t = track[:, 0].astype(np.float64)
    return np.column_stack(
        [np.interp(t_query_ms, t, track[:, 1 + j]) for j in range(track.shape[1] - 1)]
    )


def scored_mask(track: np.ndarray, horizon_ms: int, warmup_ms: int = WARMUP_MS) -> np.ndarray:
    """Samples that are scored at this horizon: past the warm-up, with the future still recorded.

    Returns:
        Boolean mask, shape (n,).
    """
    t = track[:, 0]
    return (t >= t[0] + warmup_ms) & (t + horizon_ms <= t[-1])


def jitter_mm(positions: np.ndarray) -> float:
    """Root-mean-square second difference of a position sequence, in mm per sample squared.

    A smooth trajectory has small second differences; noise that a viewer would see as shimmer
    makes them large. Compare a prediction's jitter with the raw measurements' (the no-prediction
    baseline's).

    Args:
        positions: Consecutive positions, shape (n, d).

    Returns:
        The RMS of the Euclidean norm of the second difference, or NaN if n < 3.
    """
    if len(positions) < 3:
        return float("nan")
    second = np.diff(positions, n=2, axis=0)
    return float(np.sqrt(np.mean(np.sum(second**2, axis=1))))


def added_lag_ms(
    track: np.ndarray,
    t_target_ms: np.ndarray,
    predicted: np.ndarray,
    max_lag_ms: int = 120,
) -> float:
    """Estimate how far behind (positive) or ahead (negative) of the truth a prediction runs.

    Finds the time shift `s` that minimises the RMS distance between the prediction for time
    `t` and the true position at `t - s`. A no-prediction baseline at horizon h has a lag of
    about h; a perfect predictor has 0.

    Args:
        track: The recorded track, shape (n, 1 + d).
        t_target_ms: The times the predictions are for, shape (m,).
        predicted: The predictions, shape (m, d).
        max_lag_ms: Shifts from -max_lag_ms to +max_lag_ms in 1 ms steps are tried.

    Returns:
        The best shift in milliseconds.
    """
    t0, t1 = track[0, 0], track[-1, 0]
    best_shift, best_rms = 0, np.inf
    for shift in range(-max_lag_ms, max_lag_ms + 1):
        t_shifted = t_target_ms - shift
        ok = (t_shifted >= t0) & (t_shifted <= t1)
        if ok.sum() < 3:
            continue
        diff = predicted[ok] - truth_at(track, t_shifted[ok])
        rms = float(np.sqrt(np.mean(np.sum(diff**2, axis=1))))
        if rms < best_rms:
            best_shift, best_rms = shift, rms
    return float(best_shift)


@dataclass(frozen=True)
class HorizonResult:
    """Scores for one predictor at one horizon, pooled over all evaluated tracks.

    Attributes:
        horizon_ms: The prediction horizon.
        n_samples: Number of scored samples.
        mean_mm: Mean Euclidean error.
        median_mm: Median Euclidean error.
        p95_mm: 95th-percentile Euclidean error.
        rmse_mm: Root-mean-square Euclidean error.
        jitter_mm: Sample-weighted RMS second difference of the predictions.
        lag_ms: Sample-weighted mean of the per-track added lag.
    """

    horizon_ms: int
    n_samples: int
    mean_mm: float
    median_mm: float
    p95_mm: float
    rmse_mm: float
    jitter_mm: float
    lag_ms: float


def error_vectors(
    model: Predictor, tracks: Sequence[np.ndarray], horizons_ms: Sequence[int]
) -> list[np.ndarray]:
    """Predicted minus true position for every scored sample, one (n, d) array per horizon."""
    per_h: list[list[np.ndarray]] = [[] for _ in horizons_ms]
    for track in tracks:
        pred = predict_track(model, track, horizons_ms)
        for k, h in enumerate(horizons_ms):
            mask = scored_mask(track, h)
            if not mask.any():
                continue
            per_h[k].append(pred[mask, k] - truth_at(track, track[mask, 0] + h))
    d = tracks[0].shape[1] - 1 if len(tracks) else 0
    return [np.concatenate(e) if e else np.empty((0, d)) for e in per_h]


def errors_at_horizons(
    model: Predictor, tracks: Sequence[np.ndarray], horizons_ms: Sequence[int]
) -> list[np.ndarray]:
    """Euclidean errors of every scored sample, one array per horizon (tracks concatenated)."""
    return [np.linalg.norm(e, axis=1) for e in error_vectors(model, tracks, horizons_ms)]


def mean_error_mm(
    model: Predictor, tracks: Sequence[np.ndarray], horizons_ms: Sequence[int]
) -> float:
    """Mean Euclidean error averaged over horizons: the objective predictors are tuned on."""
    errs = errors_at_horizons(model, tracks, horizons_ms)
    return float(np.mean([e.mean() for e in errs]))


def evaluate(
    model: Predictor, tracks: Sequence[np.ndarray], horizons_ms: Sequence[int]
) -> list[HorizonResult]:
    """Score a predictor on every track at every horizon.

    Returns:
        One `HorizonResult` per horizon, in the order given.
    """
    errs: list[list[np.ndarray]] = [[] for _ in horizons_ms]
    jit: list[list[tuple[int, float]]] = [[] for _ in horizons_ms]
    lags: list[list[tuple[int, float]]] = [[] for _ in horizons_ms]
    for track in tracks:
        pred = predict_track(model, track, horizons_ms)
        for k, h in enumerate(horizons_ms):
            mask = scored_mask(track, h)
            n = int(mask.sum())
            if n < 3:
                continue
            t_target = track[mask, 0] + h
            truth = truth_at(track, t_target)
            p = pred[mask, k]
            errs[k].append(np.linalg.norm(p - truth, axis=1))
            jit[k].append((n, jitter_mm(p)))
            lags[k].append((n, added_lag_ms(track, t_target, p)))
    results = []
    for k, h in enumerate(horizons_ms):
        e = np.concatenate(errs[k])
        w = np.array([n for n, _ in jit[k]], dtype=np.float64)
        results.append(
            HorizonResult(
                horizon_ms=int(h),
                n_samples=int(e.size),
                mean_mm=float(e.mean()),
                median_mm=float(np.median(e)),
                p95_mm=float(np.percentile(e, 95)),
                rmse_mm=float(np.sqrt(np.mean(e**2))),
                jitter_mm=float(np.sqrt(np.average([j**2 for _, j in jit[k]], weights=w))),
                lag_ms=float(np.average([lag for _, lag in lags[k]], weights=w)),
            )
        )
    return results
