import numpy as np
import pytest

from eyeahead.crosstalk import ViewingZoneDisplay, crosstalk_from_errors


def test_profile_floor_half_and_full() -> None:
    d = ViewingZoneDisplay(sweet_spot_halfwidth_mm=3, transition_mm=2, floor=0.01)
    lat = np.array([0.0, 3.0, -5.0, 7.0, 20.0])
    ct = d.crosstalk(lat, np.zeros_like(lat))
    np.testing.assert_allclose(ct, [0.01, 0.01, 0.505, 1.0, 1.0])


def test_depth_error_shrinks_sweet_spot() -> None:
    d = ViewingZoneDisplay(sweet_spot_halfwidth_mm=4, transition_mm=1, depth_tolerance_mm=100)
    at_focus = d.crosstalk(np.array([3.0]), np.array([0.0]))
    off_focus = d.crosstalk(np.array([3.0]), np.array([50.0]))
    assert at_focus[0] == d.floor and off_focus[0] > d.floor


def test_tolerance_matches_threshold() -> None:
    d = ViewingZoneDisplay(sweet_spot_halfwidth_mm=2, transition_mm=3, visible_threshold=0.1)
    tol = d.lateral_tolerance_mm()
    ct = d.crosstalk(np.array([tol - 1e-6, tol + 1e-6]), np.zeros(2))
    assert ct[0] <= 0.1 < ct[1]


def test_crosstalk_from_errors() -> None:
    d = ViewingZoneDisplay(sweet_spot_halfwidth_mm=1, transition_mm=1)
    err = np.array([[0.0, 5.0, 0.0], [0.5, 0, 0], [3.0, 0, 0], [-3.0, 0, 0]])
    out = crosstalk_from_errors(d, err)
    assert out["visible_fraction"] == 0.5
    assert out["crosstalk"].shape == (4,)


def test_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        ViewingZoneDisplay(transition_mm=0)
    with pytest.raises(ValueError):
        ViewingZoneDisplay(floor=0.1, visible_threshold=0.05)
