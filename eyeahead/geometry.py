"""Head-orientation geometry: direction vectors to angles, angles to eye positions.

Coordinate frame (the VIVE / Unity convention used by the VR dataset): x right, y up, z forward.
Angles are in radians. Positions are in millimetres, relative to the head's rotation centre.
"""

import numpy as np

#: Assumed offset of the cyclopean eye (midpoint between the eyes) from the head's rotation
#: centre, in the head frame (x right, y up, z forward), in millimetres. The dataset records
#: head rotation only, so eye *position* comes from rotating this offset. These values are an
#: assumption, not a measurement: see docs/decisions.md (2026-12-15, "Rotation-only head data").
DEFAULT_EYE_OFFSET_MM = np.array([0.0, 100.0, 80.0])

#: Assumed interpupillary distance in millimetres, used only to place the left and right eyes.
DEFAULT_IPD_MM = 63.0


def direction_to_yaw_pitch(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert direction vectors to yaw and pitch angles.

    Args:
        direction: Direction vectors, shape (n, 3), x right, y up, z forward. They need not be
            unit length but must not be zero.

    Returns:
        `(yaw_rad, pitch_rad)`, each shape (n,). Yaw is positive to the right, pitch positive up.
    """
    x, y, z = direction[:, 0], direction[:, 1], direction[:, 2]
    yaw_rad = np.arctan2(x, z)
    pitch_rad = np.arctan2(y, np.hypot(x, z))
    return yaw_rad, pitch_rad


def rotation_matrices(yaw_rad: np.ndarray, pitch_rad: np.ndarray) -> np.ndarray:
    """Build head-to-world rotation matrices from yaw then pitch (no roll).

    Args:
        yaw_rad: Yaw angles, shape (n,).
        pitch_rad: Pitch angles, shape (n,).

    Returns:
        Rotation matrices, shape (n, 3, 3). Each maps a head-frame vector to the world frame, and
        maps the forward axis (0, 0, 1) to the head direction for that yaw and pitch.
    """
    cy, sy = np.cos(yaw_rad), np.sin(yaw_rad)
    cp, sp = np.cos(pitch_rad), np.sin(pitch_rad)
    n = yaw_rad.shape[0]
    r_yaw = np.zeros((n, 3, 3))
    r_yaw[:, 0, 0], r_yaw[:, 0, 2] = cy, sy
    r_yaw[:, 1, 1] = 1.0
    r_yaw[:, 2, 0], r_yaw[:, 2, 2] = -sy, cy
    # Pitch up is a rotation about the x axis that lifts the forward axis towards +y.
    r_pitch = np.zeros((n, 3, 3))
    r_pitch[:, 0, 0] = 1.0
    r_pitch[:, 1, 1], r_pitch[:, 1, 2] = cp, sp
    r_pitch[:, 2, 1], r_pitch[:, 2, 2] = -sp, cp
    return r_yaw @ r_pitch


def eye_positions_mm(
    yaw_rad: np.ndarray,
    pitch_rad: np.ndarray,
    eye_offset_mm: np.ndarray = DEFAULT_EYE_OFFSET_MM,
    ipd_mm: float = DEFAULT_IPD_MM,
) -> dict[str, np.ndarray]:
    """Place the eyes in the world frame for a rotating head.

    Args:
        yaw_rad: Head yaw, shape (n,).
        pitch_rad: Head pitch, shape (n,).
        eye_offset_mm: Cyclopean eye offset from the rotation centre in the head frame.
        ipd_mm: Interpupillary distance.

    Returns:
        A dict with keys `cyclopean`, `left` and `right`, each of shape (n, 3) in millimetres.
    """
    rot = rotation_matrices(yaw_rad, pitch_rad)
    half = np.array([ipd_mm / 2.0, 0.0, 0.0])
    offsets = {
        "cyclopean": eye_offset_mm,
        "left": eye_offset_mm - half,
        "right": eye_offset_mm + half,
    }
    return {name: rot @ off for name, off in offsets.items()}
