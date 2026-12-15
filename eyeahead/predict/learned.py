"""A small temporal convolutional network (TCN) predictor in PyTorch.

Input: the last `window_ms` of the track, resampled onto a uniform grid by linear
interpolation and expressed relative to the newest sample. Output: the displacement from the
newest sample at each trained horizon. Resampling makes the model independent of the uneven
sample timing; predicting displacements (not absolute positions) makes it independent of where
the head happens to point.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from eyeahead.metrics import scored_mask, truth_at


def history_windows(
    track: np.ndarray, anchors: np.ndarray, window_ms: int, step_ms: int
) -> np.ndarray:
    """Resample the history before each anchor sample onto a uniform grid.

    Only samples at or before each anchor are used: the grid ends exactly at the anchor's
    timestamp, so interpolation never looks ahead.

    Args:
        track: Shape (n, 1 + d).
        anchors: Indices of the newest sample of each window, shape (m,).
        window_ms: Length of history.
        step_ms: Grid spacing.

    Returns:
        Windows of shape (m, n_steps, d), oldest first, each relative to its anchor position.
    """
    t = track[:, 0].astype(np.float64)
    n_steps = window_ms // step_ms + 1
    offsets = np.arange(-(n_steps - 1), 1) * step_ms
    grid = t[anchors][:, None] + offsets[None, :]
    d = track.shape[1] - 1
    out = np.empty((len(anchors), n_steps, d))
    for j in range(d):
        out[:, :, j] = np.interp(grid, t, track[:, 1 + j])
    return out - track[anchors, 1:][:, None, :]


class _TCN(nn.Module):
    """Three dilated causal convolutions, then a linear head on the newest time step."""

    def __init__(self, n_dims: int, n_out: int, channels: int) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = n_dims
        for dilation in (1, 2, 4):
            layers += [
                nn.ConstantPad1d((2 * dilation, 0), 0.0),
                nn.Conv1d(c_in, channels, kernel_size=3, dilation=dilation),
                nn.ReLU(),
            ]
            c_in = channels
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(channels, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map windows (batch, steps, dims) to outputs (batch, n_out)."""
        h = self.body(x.transpose(1, 2))
        return self.head(h[:, :, -1])


class TemporalCNN:
    """Temporal CNN that predicts displacement at a fixed set of horizons.

    Args:
        horizons_ms: Horizons the model is trained for. `predict` accepts only these.
        window_ms: History length fed to the network.
        step_ms: Resampling grid spacing (the dataset averages about 8.3 ms per sample).
        channels: Convolution width.
        epochs: Maximum training epochs.
        batch_size: Training batch size.
        lr: Adam learning rate.
        max_train_samples: Training windows drawn (seeded) from the training tracks.
        val_fraction: Fraction of training tracks held out for early stopping.
        seed: Seed for sampling, initialisation and shuffling.
    """

    name = "temporal CNN"

    def __init__(
        self,
        horizons_ms: Sequence[int] = (20, 40, 60),
        window_ms: int = 200,
        step_ms: int = 8,
        channels: int = 32,
        epochs: int = 30,
        batch_size: int = 512,
        lr: float = 1e-3,
        max_train_samples: int = 200_000,
        val_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        self.horizons_ms = tuple(int(h) for h in horizons_ms)
        self.window_ms = window_ms
        self.step_ms = step_ms
        self.channels = channels
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.max_train_samples = max_train_samples
        self.val_fraction = val_fraction
        self.seed = seed
        self.net: _TCN | None = None
        self.scale_mm = 1.0
        self.history: list[tuple[float, float]] = []

    def _samples(
        self, tracks: Sequence[np.ndarray], max_samples: int, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw training windows and their displacement targets from `tracks`."""
        h_max = max(self.horizons_ms)
        candidates = []
        for ti, track in enumerate(tracks):
            idx = np.flatnonzero(scored_mask(track, h_max, warmup_ms=self.window_ms))
            candidates.append(np.column_stack([np.full(len(idx), ti), idx]))
        pool = np.concatenate(candidates)
        pick = pool[rng.choice(len(pool), size=min(max_samples, len(pool)), replace=False)]
        xs, ys = [], []
        for ti in np.unique(pick[:, 0]):
            track = tracks[ti]
            anchors = np.sort(pick[pick[:, 0] == ti, 1])
            xs.append(history_windows(track, anchors, self.window_ms, self.step_ms))
            t_a = track[anchors, 0]
            target = [truth_at(track, t_a + h) - track[anchors, 1:] for h in self.horizons_ms]
            ys.append(np.stack(target, axis=1).reshape(len(anchors), -1))
        return np.concatenate(xs), np.concatenate(ys)

    def fit(self, tracks: Sequence[np.ndarray]) -> None:
        """Train on windows drawn from `tracks`, early-stopping on held-out tracks."""
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        order = rng.permutation(len(tracks))
        n_val = max(1, int(round(self.val_fraction * len(tracks))))
        val_tracks = [tracks[i] for i in order[:n_val]]
        train_tracks = [tracks[i] for i in order[n_val:]] or val_tracks
        x_tr, y_tr = self._samples(train_tracks, self.max_train_samples, rng)
        x_va, y_va = self._samples(val_tracks, max(1, self.max_train_samples // 5), rng)
        self.scale_mm = float(np.std(y_tr)) or 1.0

        def tensor(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(a / self.scale_mm, dtype=torch.float32)

        xt, yt, xv, yv = tensor(x_tr), tensor(y_tr), tensor(x_va), tensor(y_va)
        n_dims = x_tr.shape[2]
        net = _TCN(n_dims, y_tr.shape[1], self.channels)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        best_state, best_val, patience = None, np.inf, 0
        gen = torch.Generator().manual_seed(self.seed)
        self.history = []
        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(len(xt), generator=gen)
            total = 0.0
            for b in range(0, len(xt), self.batch_size):
                i = perm[b : b + self.batch_size]
                loss = _mean_distance(net(xt[i]), yt[i], n_dims)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach()) * len(i)
            net.eval()
            with torch.no_grad():
                val = float(_mean_distance(net(xv), yv, n_dims))
            self.history.append((total / len(xt), val))
            if val < best_val - 1e-5:
                best_val, patience = val, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                patience += 1
                if patience >= 4:
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        self.net = net

    def predict_track(self, track: np.ndarray, horizons_ms: Sequence[int]) -> np.ndarray:
        """Predict at every sample with at least `window_ms` of history; NaN elsewhere."""
        if self.net is None:
            raise RuntimeError("TemporalCNN.predict_track called before fit")
        cols = [self._horizon_index(h) for h in horizons_ms]
        n, d = track.shape[0], track.shape[1] - 1
        out = np.full((n, len(horizons_ms), d), np.nan)
        t = track[:, 0]
        anchors = np.flatnonzero(t >= t[0] + self.window_ms)
        for b in range(0, len(anchors), 8192):
            a = anchors[b : b + 8192]
            x = history_windows(track, a, self.window_ms, self.step_ms)
            with torch.no_grad():
                y = self.net(torch.as_tensor(x / self.scale_mm, dtype=torch.float32)).numpy()
            y = y.reshape(len(a), len(self.horizons_ms), d) * self.scale_mm
            out[a] = track[a, 1:][:, None, :] + y[:, cols]
        return out

    def predict(self, history: np.ndarray, horizon_ms: int) -> np.ndarray:
        """Predict `horizon_ms` past the last sample of `history`."""
        return self.predict_track(history, [horizon_ms])[-1, 0]

    def _horizon_index(self, horizon_ms: int) -> int:
        if int(horizon_ms) not in self.horizons_ms:
            raise ValueError(f"trained for horizons {self.horizons_ms}, not {horizon_ms}")
        return self.horizons_ms.index(int(horizon_ms))


def _mean_distance(pred: torch.Tensor, target: torch.Tensor, n_dims: int) -> torch.Tensor:
    """Mean Euclidean distance per horizon: the same quantity the benchmark reports."""
    diff = (pred - target).reshape(len(pred), -1, n_dims)
    return torch.sqrt((diff**2).sum(-1) + 1e-12).mean()
