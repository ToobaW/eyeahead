from pathlib import Path

import numpy as np
import pytest

from eyeahead.data.vr_head_eye import (
    eye_position_tracks,
    find_trials,
    fresh_head_samples,
    load_trial,
    parse_trial_name,
    split_at_gaps,
    timestamps_to_ms,
)


def test_parse_trial_name() -> None:
    assert parse_trial_name("User6_ArcSmoothPursuit_1.csv") == (6, "ArcSmoothPursuit", 1)
    assert parse_trial_name("Object6_ArcSmoothPursuit_1.csv") is None


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e4])
def test_timestamp_units(scale: float) -> None:
    t_ms = np.arange(0, 1000, 8)
    np.testing.assert_array_equal(timestamps_to_ms(100 + t_ms * scale), t_ms)


def test_split_at_gaps() -> None:
    t = np.array([0, 8, 16, 200, 208, 216])
    assert split_at_gaps(t) == [slice(0, 3), slice(3, 6)]


def _write_trial(path: Path, n: int = 400) -> None:
    rows = ["time,lx,ly,lz,rx,ry,rz,hx,hy,hz"]
    for i in range(n):
        t_s = i * 0.008
        yaw = 0.3 * np.sin(t_s)
        head = (np.sin(yaw), 0.0, np.cos(yaw))
        eye = (0, 0, 1) if i % 50 else (0, 0, 0)  # a blink every 50 samples
        rows.append(",".join(str(v) for v in (t_s, *eye, *eye, *head)))
    rows.append(rows[-1])  # duplicated final row
    rows.append("9.0,0,0,1,0,0,1,0,0,0")  # zero head vector: dropped
    path.write_text("\n".join(rows) + "\n")


def test_load_trial_and_tracks(tmp_path: Path) -> None:
    folder = tmp_path / "User3"
    folder.mkdir()
    path = folder / "User3_LinearSmoothPursuit_2.csv"
    _write_trial(path)
    (folder / "Object3_LinearSmoothPursuit_2.csv").write_text("x\n")
    assert find_trials(tmp_path) == [path]

    trial = load_trial(path)
    assert (trial.user, trial.task, trial.trial) == (3, "LinearSmoothPursuit", 2)
    assert len(trial.t_ms) == 400
    assert np.all(np.diff(trial.t_ms) > 0)
    np.testing.assert_allclose(np.linalg.norm(trial.head_dir, axis=1), 1.0)

    tracks = eye_position_tracks(trial)
    assert len(tracks) == 1 and tracks[0].shape == (400, 4)
    # Straight ahead at t = 0: the eye sits at the default offset.
    np.testing.assert_allclose(tracks[0][0, 1:], [0, 100, 80], atol=1e-9)


def test_fresh_head_samples_drops_exact_repeats() -> None:
    head = np.array([[0, 0, 1.0], [0, 0, 1.0], [0.1, 0, 1.0], [0.1, 0, 1.0], [0.2, 0, 1.0]])
    np.testing.assert_array_equal(fresh_head_samples(head), [True, False, True, False, True])
