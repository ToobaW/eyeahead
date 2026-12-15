import numpy as np

from eyeahead.metrics import added_lag_ms, evaluate, jitter_mm, scored_mask, truth_at
from eyeahead.predict import LastValue


def _ramp(n: int = 300, speed_mm_per_ms: float = 0.1) -> np.ndarray:
    t = np.arange(n) * 8
    return np.column_stack([t, t * speed_mm_per_ms, np.zeros(n)])


def test_truth_at_interpolates() -> None:
    track = _ramp()
    np.testing.assert_allclose(truth_at(track, np.array([4.0, 20.0])), [[0.4, 0], [2.0, 0]])


def test_scored_mask_excludes_warmup_and_end() -> None:
    track = _ramp(n=100)
    mask = scored_mask(track, horizon_ms=40, warmup_ms=200)
    t = track[:, 0]
    assert t[mask].min() >= 200 and t[mask].max() + 40 <= t[-1]


def test_jitter_zero_on_line_and_positive_with_noise() -> None:
    line = np.column_stack([np.arange(10.0), np.zeros(10)])
    assert jitter_mm(line) == 0.0
    noisy = line + np.random.default_rng(0).normal(0, 1, line.shape)
    assert jitter_mm(noisy) > 0.5


def test_last_value_lags_by_horizon_on_a_ramp() -> None:
    track = _ramp()
    t_target = track[30:200, 0] + 40.0
    lag = added_lag_ms(track, t_target, track[30:200, 1:])
    assert lag == 40.0


def test_evaluate_last_value_on_ramp() -> None:
    track = _ramp(speed_mm_per_ms=0.1)
    (res20, res60) = evaluate(LastValue(), [track], [20, 60])
    # On a constant-speed ramp the no-prediction error is exactly speed * horizon.
    np.testing.assert_allclose([res20.mean_mm, res60.mean_mm], [2.0, 6.0])
    assert res20.lag_ms == 20.0 and res60.lag_ms == 60.0
    assert res20.n_samples > 0
