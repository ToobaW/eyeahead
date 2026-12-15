import numpy as np
import pytest

from eyeahead.data.synthetic import synthetic_track, synthetic_tracks
from eyeahead.metrics import mean_error_mm
from eyeahead.predict import LastValue, Predictor, StreamingPredictor

torch = pytest.importorskip("torch")
from eyeahead.predict.learned import TemporalCNN, history_windows  # noqa: E402


def test_history_windows_never_look_ahead() -> None:
    track = synthetic_track(duration_ms=1000, seed=0)
    anchors = np.array([40, 80])
    before = history_windows(track, anchors, window_ms=200, step_ms=8)
    changed = track.copy()
    changed[81:, 1:] += 1000.0  # only the future of the last anchor changes
    after = history_windows(changed, anchors, window_ms=200, step_ms=8)
    np.testing.assert_array_equal(before, after)
    assert before.shape == (2, 26, 3)
    np.testing.assert_allclose(before[:, -1], 0.0)


def test_learned_trains_predicts_and_beats_no_prediction() -> None:
    train, test = synthetic_tracks(6, seed=1), synthetic_tracks(2, seed=2)
    model = TemporalCNN(epochs=8, max_train_samples=4000, seed=0)
    assert isinstance(model, Predictor) and isinstance(model, StreamingPredictor)
    model.fit(train)
    assert model.history
    assert mean_error_mm(model, test, [20, 40, 60]) < mean_error_mm(LastValue(), test, [20, 40, 60])
    track = test[0]
    full = model.predict_track(track, [40])
    np.testing.assert_allclose(model.predict(track[:150], 40), full[149, 0], rtol=1e-5, atol=1e-5)
    assert np.isnan(full[0, 0]).all()
    with pytest.raises(ValueError):
        model.predict(track, 30)


def test_learned_is_reproducible() -> None:
    train = synthetic_tracks(3, seed=4)
    a = TemporalCNN(epochs=2, max_train_samples=1000, seed=7)
    b = TemporalCNN(epochs=2, max_train_samples=1000, seed=7)
    a.fit(train)
    b.fit(train)
    assert a.history == b.history
