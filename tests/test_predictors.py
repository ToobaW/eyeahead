import numpy as np
import pytest

from eyeahead.data.synthetic import synthetic_track, synthetic_tracks
from eyeahead.metrics import evaluate, mean_error_mm
from eyeahead.predict import (
    ConstantVelocityKalman,
    LastValue,
    OneEuro,
    Predictor,
    StreamingPredictor,
    predict_track,
)

HORIZONS = [20, 40, 60]


def _line(n: int = 200) -> np.ndarray:
    t = np.cumsum(np.r_[0, np.random.default_rng(1).integers(6, 11, n - 1)])
    return np.column_stack([t, 0.05 * t + 3.0, -0.02 * t])


@pytest.mark.parametrize("model", [LastValue(), ConstantVelocityKalman(), OneEuro()])
def test_interface_and_streaming_matches_predict(model: Predictor) -> None:
    assert isinstance(model, Predictor) and isinstance(model, StreamingPredictor)
    track = synthetic_track(duration_ms=600, seed=3)
    full = predict_track(model, track, HORIZONS)
    assert full.shape == (len(track), 3, 3)
    for i in (5, 40, len(track) - 1):
        for k, h in enumerate(HORIZONS):
            np.testing.assert_allclose(model.predict(track[: i + 1], h), full[i, k])


@pytest.mark.parametrize(
    "model",
    [
        ConstantVelocityKalman(accel_psd=1e3, meas_var_mm2=0.01),
        OneEuro(min_cutoff_hz=1.0, beta=1.0, d_cutoff_hz=5),
    ],
)
def test_filters_extrapolate_constant_velocity(model: Predictor) -> None:
    track = _line()
    pred = predict_track(model, track, [40])
    truth = np.array([0.05 * (track[-1, 0] + 40) + 3.0, -0.02 * (track[-1, 0] + 40)])
    np.testing.assert_allclose(pred[-1, 0], truth, atol=0.3)


def test_fit_tunes_and_beats_no_prediction() -> None:
    train, test = synthetic_tracks(4, seed=1), synthetic_tracks(3, seed=2)
    baseline = mean_error_mm(LastValue(), test, HORIZONS)
    for model in (ConstantVelocityKalman(fit_max_samples=3000), OneEuro(fit_max_samples=3000)):
        model.fit(train)
        assert model.tuning_results
        assert mean_error_mm(model, test, HORIZONS) < baseline


def test_kalman_reduces_jitter_compared_with_raw_extrapolation() -> None:
    track = synthetic_track(duration_ms=4000, noise_mm=1.0, seed=5)
    smooth = evaluate(ConstantVelocityKalman(accel_psd=1e4, meas_var_mm2=1.0), [track], [40])[0]
    raw = evaluate(ConstantVelocityKalman(accel_psd=1e9, meas_var_mm2=1e-4), [track], [40])[0]
    assert smooth.jitter_mm < raw.jitter_mm
