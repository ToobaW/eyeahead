import numpy as np

from eyeahead.geometry import direction_to_yaw_pitch, eye_positions_mm, rotation_matrices


def test_yaw_pitch_of_axes() -> None:
    dirs = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 1, 1]], dtype=float)
    yaw, pitch = direction_to_yaw_pitch(dirs)
    np.testing.assert_allclose(yaw[:2], [0, np.pi / 2], atol=1e-12)
    np.testing.assert_allclose(pitch, [0, 0, np.pi / 2, np.pi / 4], atol=1e-12)


def test_rotation_maps_forward_to_direction() -> None:
    rng = np.random.default_rng(0)
    dirs = rng.normal(size=(50, 3))
    dirs[:, 2] = np.abs(dirs[:, 2]) + 0.1
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    yaw, pitch = direction_to_yaw_pitch(dirs)
    rot = rotation_matrices(yaw, pitch)
    np.testing.assert_allclose(rot @ np.array([0, 0, 1.0]), dirs, atol=1e-12)
    np.testing.assert_allclose(
        rot @ np.swapaxes(rot, 1, 2), np.broadcast_to(np.eye(3), rot.shape), atol=1e-12
    )


def test_eyes_straight_ahead_and_ipd() -> None:
    eyes = eye_positions_mm(np.zeros(1), np.zeros(1), np.array([0, 100.0, 80.0]), ipd_mm=60)
    np.testing.assert_allclose(eyes["cyclopean"][0], [0, 100, 80])
    np.testing.assert_allclose(eyes["right"][0] - eyes["left"][0], [60, 0, 0])


def test_yaw_moves_eye_on_a_circle() -> None:
    eyes = eye_positions_mm(np.array([np.pi / 2]), np.zeros(1), np.array([0, 0, 80.0]))
    np.testing.assert_allclose(eyes["cyclopean"][0], [80, 0, 0], atol=1e-9)
