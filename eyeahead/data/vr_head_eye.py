"""Loader for the paired head and eye movements in VR dataset (Rubow et al., Sci Data 2024).

Data: doi:10.6084/m9.figshare.25749378.v5, CC BY 4.0. See data/README.md for download steps.

Each trial is a CSV with one header line and ten columns: timestamp, left eye direction (x, y, z)
in the head frame, right eye direction in the head frame, and head direction in the world frame.
"""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from eyeahead.geometry import direction_to_yaw_pitch, eye_positions_mm

TASKS = (
    "LinearSmoothPursuit",
    "ArcSmoothPursuit",
    "RapidVisualSearch",
    "RapidVisualSearchAvoidance",
)

_TRIAL_RE = re.compile(r"^User(?P<user>\d+)_(?P<task>[A-Za-z]+)_(?P<trial>\d+)\.csv$")

#: Gaps longer than this split a trial into separate segments, so no predictor bridges a
#: tracking dropout.
MAX_GAP_MS = 50


@dataclass(frozen=True)
class Trial:
    """One recorded trial, converted to integer-millisecond timestamps.

    Attributes:
        user: Participant id (1 to 25).
        task: One of `TASKS`.
        trial: Repetition index (0, 1 or 2).
        t_ms: Timestamps, shape (n,), integer milliseconds from the trial start.
        head_dir: Head direction unit vectors in the world frame, shape (n, 3).
        left_eye_dir: Left eye direction in the head frame, shape (n, 3); zeros during blinks.
        right_eye_dir: Right eye direction in the head frame, shape (n, 3); zeros during blinks.
    """

    user: int
    task: str
    trial: int
    t_ms: np.ndarray
    head_dir: np.ndarray
    left_eye_dir: np.ndarray
    right_eye_dir: np.ndarray


def parse_trial_name(name: str) -> tuple[int, str, int] | None:
    """Parse `User6_ArcSmoothPursuit_1.csv` into `(6, "ArcSmoothPursuit", 1)`.

    Returns:
        The parsed parts, or None if the name is not a head/eye trial file.
    """
    match = _TRIAL_RE.match(name)
    if match is None:
        return None
    return int(match["user"]), match["task"], int(match["trial"])


def timestamps_to_ms(raw: np.ndarray) -> np.ndarray:
    """Convert raw timestamps to integer milliseconds from the first sample.

    The dataset paper does not state the timestamp unit, so the unit is inferred from the median
    step: about 8.3 ms at 120 Hz means seconds give a step near 0.008, milliseconds near 8, and
    .NET ticks (100 ns) near 83,000.

    Args:
        raw: Raw timestamp column, shape (n,).

    Returns:
        Integer milliseconds, shape (n,), starting at 0.

    Raises:
        ValueError: If the step size matches no known unit.
    """
    raw = raw.astype(np.float64)
    step = float(np.median(np.diff(raw)))
    if 1e-3 <= step <= 0.1:
        scale = 1e3  # seconds
    elif 1.0 <= step <= 100.0:
        scale = 1.0  # milliseconds
    elif 1e4 <= step <= 1e6:
        scale = 1e-4  # 100 ns ticks
    else:
        raise ValueError(f"cannot infer timestamp unit from median step {step}")
    return np.round((raw - raw[0]) * scale).astype(np.int64)


def load_trial(path: Path) -> Trial:
    """Load one trial CSV.

    Rows with a zero-length head direction are dropped, timestamps are made strictly increasing
    (later duplicates are dropped) and head directions are normalised to unit length.

    Args:
        path: Path to a `User<id>_<Task>_<n>.csv` file.

    Returns:
        The trial.

    Raises:
        ValueError: If the file name or column count is not as the dataset documents.
    """
    parsed = parse_trial_name(path.name)
    if parsed is None:
        raise ValueError(f"not a head/eye trial file: {path.name}")
    frame = pd.read_csv(path)
    if frame.shape[1] < 10:
        raise ValueError(f"{path.name}: expected 10 columns, found {frame.shape[1]}")
    values = frame.iloc[:, :10].to_numpy(dtype=np.float64)
    values = values[np.all(np.isfinite(values), axis=1)]
    head = values[:, 7:10]
    head_norm = np.linalg.norm(head, axis=1)
    valid = head_norm > 1e-6
    values, head, head_norm = values[valid], head[valid], head_norm[valid]

    t_ms = timestamps_to_ms(values[:, 0])
    # Keep a sample only if it is later than every sample before it: drops duplicates and
    # out-of-order rows, so time is strictly increasing.
    keep = np.ones(len(t_ms), dtype=bool)
    keep[1:] = t_ms[1:] > np.maximum.accumulate(t_ms)[:-1]
    user, task, trial = parsed
    return Trial(
        user=user,
        task=task,
        trial=trial,
        t_ms=t_ms[keep],
        head_dir=(head / head_norm[:, None])[keep],
        left_eye_dir=values[keep, 1:4],
        right_eye_dir=values[keep, 4:7],
    )


def find_trials(root: Path) -> list[Path]:
    """List every head/eye trial CSV under `root`, sorted by user, task and repetition."""
    paths = [p for p in root.rglob("*.csv") if parse_trial_name(p.name) is not None]
    return sorted(paths, key=lambda p: parse_trial_name(p.name))


def split_at_gaps(t_ms: np.ndarray, max_gap_ms: int = MAX_GAP_MS) -> list[slice]:
    """Split a timeline into segments wherever consecutive samples are more than `max_gap_ms` apart.

    Returns:
        Slices into `t_ms`, one per segment, in order.
    """
    breaks = np.flatnonzero(np.diff(t_ms) > max_gap_ms) + 1
    edges = np.concatenate([[0], breaks, [len(t_ms)]])
    return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]


def fresh_head_samples(head_dir: np.ndarray) -> np.ndarray:
    """Mask of samples whose head direction differs from the previous sample's.

    About a quarter of the dataset's rows repeat the previous head direction exactly: the file
    is written at the eye tracker's rate (about 120 Hz) but the head pose appears to update
    only once per rendered frame (the headset renders at 90 Hz). A repeated value is not a new
    measurement, so treating it as one tells a filter the head briefly stopped.

    Returns:
        Boolean mask, shape (n,); the first sample is always kept.
    """
    keep = np.ones(len(head_dir), dtype=bool)
    keep[1:] = np.any(head_dir[1:] != head_dir[:-1], axis=1)
    return keep


def eye_position_tracks(
    trial: Trial, min_duration_ms: int = 1000, drop_repeats: bool = True
) -> list[np.ndarray]:
    """Turn a trial into cyclopean eye-position tracks, one per gap-free segment.

    Args:
        trial: A loaded trial.
        min_duration_ms: Segments shorter than this are dropped.
        drop_repeats: Drop rows that repeat the previous head direction (see
            `fresh_head_samples`).

    Returns:
        Tracks of shape (n, 4): `t_ms`, then eye x, y, z in millimetres.
    """
    keep = fresh_head_samples(trial.head_dir) if drop_repeats else np.ones(len(trial.t_ms), bool)
    t_all = trial.t_ms[keep]
    yaw_rad, pitch_rad = direction_to_yaw_pitch(trial.head_dir[keep])
    eye_mm = eye_positions_mm(yaw_rad, pitch_rad)["cyclopean"]
    tracks = []
    for seg in split_at_gaps(t_all):
        t_ms = t_all[seg]
        if len(t_ms) < 2 or t_ms[-1] - t_ms[0] < min_duration_ms:
            continue
        tracks.append(np.column_stack([t_ms, eye_mm[seg]]))
    return tracks
