import numpy as np

import eyeahead
from eyeahead.predict import Predictor


def test_version() -> None:
    assert eyeahead.__version__ == "0.1.0"


def test_predictor_interface_is_structural() -> None:
    class LastValue:
        def fit(self, tracks):
            pass

        def predict(self, history, horizon_ms):
            return history[-1, 1:]

    history = np.array([[0, 1.0, 2.0], [10, 1.5, 2.5]])
    model = LastValue()
    assert isinstance(model, Predictor)
    np.testing.assert_allclose(model.predict(history, horizon_ms=20), [1.5, 2.5])
