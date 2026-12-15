"""A viewing-zone model of an eye-tracked 3D display.

An eye-tracked autostereoscopic or light field display aims a view at each tracked eye. Around
the aimed position there is a sweet spot where the eye sees only its own view (plus the optics'
fixed leakage). Past the sweet spot the neighbouring view fades in over a transition band; at the
middle of the band the eye sees both views equally (50% crosstalk).

Coordinates follow eyeahead.geometry: x lateral (across the display), z depth (towards the
display). Vertical error is ignored, as for a display with horizontal parallax only.

The numbers that describe a real display (sweet-spot width, transition width, depth tolerance,
visibility threshold) are parameters, not facts we know: the benchmark sweeps them rather than
claiming one product's values. See docs/decisions.md.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ViewingZoneDisplay:
    """Parameters of the viewing-zone model.

    Attributes:
        sweet_spot_halfwidth_mm: Lateral offset from the aimed position within which the eye
            sees only the optics' floor crosstalk.
        transition_mm: Lateral distance over which crosstalk rises from the floor to 50%.
        depth_tolerance_mm: Depth error at which the sweet spot has shrunk to zero. The zone is
            diamond-shaped: the usable half-width falls linearly with depth error.
        floor: Crosstalk fraction the optics leak even with perfect tracking.
        visible_threshold: Crosstalk fraction above which a frame counts as visibly ghosted.
    """

    sweet_spot_halfwidth_mm: float = 3.0
    transition_mm: float = 2.0
    depth_tolerance_mm: float = 100.0
    floor: float = 0.01
    visible_threshold: float = 0.05

    def __post_init__(self) -> None:
        if self.sweet_spot_halfwidth_mm < 0 or self.transition_mm <= 0:
            raise ValueError("sweet spot must be >= 0 mm and transition > 0 mm")
        if self.depth_tolerance_mm <= 0:
            raise ValueError("depth tolerance must be > 0 mm")
        if not 0 <= self.floor < self.visible_threshold <= 1:
            raise ValueError("need 0 <= floor < visible_threshold <= 1")

    def crosstalk(self, lateral_err_mm: np.ndarray, depth_err_mm: np.ndarray) -> np.ndarray:
        """Crosstalk fraction (0 to 1) seen by an eye at the given tracking errors.

        Args:
            lateral_err_mm: Actual minus aimed lateral position, any shape.
            depth_err_mm: Actual minus aimed depth, same shape.

        Returns:
            Crosstalk fraction, same shape: `floor` inside the sweet spot, 0.5 one transition
            width past it, 1.0 (the eye fully in the wrong view) two transition widths past it.
        """
        shrink = np.clip(1.0 - np.abs(depth_err_mm) / self.depth_tolerance_mm, 0.0, 1.0)
        halfwidth = self.sweet_spot_halfwidth_mm * shrink
        excess = np.clip((np.abs(lateral_err_mm) - halfwidth) / (2.0 * self.transition_mm), 0, 1)
        return self.floor + (1.0 - self.floor) * excess

    def lateral_tolerance_mm(self) -> float:
        """Lateral error (at zero depth error) where crosstalk reaches the visibility threshold."""
        frac = (self.visible_threshold - self.floor) / (1.0 - self.floor)
        return self.sweet_spot_halfwidth_mm + 2.0 * self.transition_mm * frac


def crosstalk_from_errors(
    display: ViewingZoneDisplay, err_mm: np.ndarray
) -> dict[str, float | np.ndarray]:
    """Score eye-position errors on a display, frame by frame.

    Args:
        display: The display model.
        err_mm: Actual minus predicted eye position per frame, shape (n, 3) as (x, y, z).

    Returns:
        A dict with `crosstalk` (per-frame fraction, shape (n,)), `visible_fraction` (share of
        frames above the visibility threshold) and `mean_crosstalk`.
    """
    ct = display.crosstalk(err_mm[:, 0], err_mm[:, 2])
    return {
        "crosstalk": ct,
        "visible_fraction": float(np.mean(ct > display.visible_threshold)),
        "mean_crosstalk": float(np.mean(ct)),
    }
