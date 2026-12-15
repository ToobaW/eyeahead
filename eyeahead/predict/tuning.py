"""Grid search used by the filter predictors' `fit`."""

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from eyeahead.predict.base import Predictor


def subsample_tracks(
    tracks: Sequence[np.ndarray], max_samples: int, seed: int = 0
) -> list[np.ndarray]:
    """Pick whole tracks in a seeded random order until about `max_samples` samples are taken.

    Tuning on a subsample keeps `fit` fast; whole tracks are kept so filters see real
    continuous motion.
    """
    order = np.random.default_rng(seed).permutation(len(tracks))
    picked, total = [], 0
    for i in order:
        if total >= max_samples:
            break
        picked.append(tracks[i])
        total += len(tracks[i])
    return picked


def grid_search(
    make: Callable[..., Predictor],
    grid: Mapping[str, Sequence[Any]],
    tracks: Sequence[np.ndarray],
    horizons_ms: Sequence[int],
) -> tuple[dict[str, Any], float, list[tuple[dict[str, Any], float]]]:
    """Try every parameter combination and keep the one with the lowest mean error.

    Args:
        make: Builds an untuned predictor from keyword parameters.
        grid: Parameter name to candidate values.
        tracks: Tuning tracks.
        horizons_ms: Horizons whose mean errors are averaged into the objective.

    Returns:
        `(best_params, best_error_mm, all_results)`.
    """
    from eyeahead.metrics import mean_error_mm  # imported here to avoid an import cycle

    names = list(grid)
    results = []
    for values in itertools.product(*(grid[n] for n in names)):
        params = dict(zip(names, values, strict=True))
        results.append((params, mean_error_mm(make(**params), tracks, horizons_ms)))
    best_params, best_err = min(results, key=lambda r: r[1])
    return best_params, best_err, results
