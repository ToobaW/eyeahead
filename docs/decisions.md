# Decision log

One short, dated entry per non-obvious design choice: what was chosen, what was rejected, and why.
Newest entries at the bottom.

<!--
## YYYY-MM-DD: Title
**Chose:** ...
**Rejected:** ...
**Why:** ...
-->

## 2026-12-15: VR dataset for the prediction core
**Chose:** Rubow et al. 2024 (EyeTrackingVRDataset, CC BY 4.0): 25 people, 4 tasks, about 120 Hz.
**Rejected:** using it before checking the licence; the article's own CC BY-NC-ND licence
covers the paper text, not the figshare data, so it does not restrict the code or results.
**Why:** dense, open head-motion data with both smooth pursuit and fast search, which are the
easy and the hard case for a predictor.

## 2026-12-15: Rotation-only head data, so eye position comes from a neck-pivot model
**Chose:** predict the cyclopean eye position in millimetres, computed by rotating an assumed
offset (0, 100, 80) mm (up, forward) from the head's rotation centre by the recorded head yaw and
pitch.
**Rejected:** predicting raw angles (a display cares about where the eyes are, in mm, not where
they point); predicting eye-in-head gaze (it moves the pupil by only a few millimetres).
**Why:** the dataset has head rotation but no head translation, so real seated sway is missing
and errors will be lower than on a real HUD. The offset is an assumption, not a measurement;
errors scale roughly with its length (about 128 mm), so a different offset rescales the numbers
but not the ranking of predictors. Phase 3 (DriveMotion) has real head translation.

## 2026-12-15: Split by participant
**Chose:** train on participants 1-18, test on 19-25, fixed.
**Rejected:** a random split of samples or trials.
**Why:** samples from one person's trial are strongly correlated; mixing them across train and
test would score memorisation of that person. A product must work on new viewers.

## 2026-12-15: One shared scoring rule
**Chose:** every predictor is scored on the same samples: those at least 200 ms into a
gap-free segment and with the true future position recorded. Truth at `t + h` is linearly
interpolated. Segments are split at gaps over 50 ms.
**Why:** the learned model needs 200 ms of history; scoring filters on extra early samples
would make the comparison unfair.

## 2026-12-15: Constant-velocity Kalman filter
**Chose:** per-axis position-velocity model with white-noise acceleration, propagated over the
real time step; noise levels tuned by grid search on training data for the mean error over
20/40/60 ms.
**Rejected:** constant-acceleration model (it extrapolates a second, noisier derivative, which amplifies sensor noise at long horizons; worth testing later);
hand-picked noise levels.
**Why:** it is the standard baseline in head-tracking prediction, it handles uneven sampling
exactly, and tuning on data rather than by hand makes the baseline as strong as it fairly can
be, so the learned model has to earn its place.

## 2026-12-15: One Euro filter as a predictor
**Chose:** the One Euro filter (Casiez et al. 2012) with prediction = filtered position +
filtered derivative x horizon. The derivative is taken from the raw signal.
**Rejected:** taking the derivative against the previous *filtered* value, as some
implementations do: on steady motion the filtered value lags, which inflates the derivative and
overshoots the prediction (a unit test caught this).
**Why:** One Euro is what many interactive trackers ship for jitter control; it is a fair
"what people actually use" baseline. Its speed-adaptive cutoff trades jitter against lag.

## 2026-12-15: Small temporal CNN as the learned model
**Chose:** three dilated causal 1-D convolutions (32 channels, about 7k parameters) over the
last 200 ms, resampled to an 8 ms grid and expressed relative to the newest sample; it outputs
displacements at 20, 40 and 60 ms. Loss is mean Euclidean error, the reported metric.
Early-stopped on held-out training tracks.
**Rejected:** an LSTM (sequential, slower to train on CPU, no gain expected at a 25-step window);
predicting absolute positions (would have to learn every head direction).
**Why:** a TCN is small enough to run per frame on an embedded GPU or CPU, trains in minutes on
a laptop CPU, and is easy to inspect.

## 2026-12-15: Widened the filter tuning grids after the first real run
**Chose:** Kalman grid now spans acceleration PSD 1e1 to 1e7 mm^2/s^3 and measurement noise
1e-4 to 10 mm^2; One Euro grid adds cutoffs of 30 and 100 Hz, beta 3.0 and derivative cutoffs
2 to 100 Hz; the CNN's epoch cap doubled to 60. Widened three times, until no tuned value sat on
an edge it could usefully move past. A 100 Hz One Euro cutoff at 120 Hz sampling means
"no position smoothing", which is a valid end point, not an unexplored edge. The Kalman
filter's tuned values sit at the small-noise corner, but its gains depend only on the ratio of
the two noise levels, and the same ratio (1e6) won at every grid tried, with identical test
error, so that corner is a ridge, not a missed optimum.
**Rejected:** keeping the first run's numbers.
**Why:** on the first run both filters' best values sat on the edge of their grids and the CNN
never early-stopped, so none of them was properly tuned. A baseline tuned at a grid edge
understates what it can do and flatters the learned model.

## 2026-12-15: Dropped the "true jitter" column
**Chose:** report jitter of each prediction only, read against the no-prediction row (the raw
measurements).
**Rejected:** jitter of the interpolated ground truth at `t + h`.
**Why:** interpolating between samples at a horizon-dependent offset smooths the truth by a
different amount at each horizon, so that column changed with the horizon for no physical
reason.

## 2026-12-15: Drop repeated head samples
**Chose:** drop rows whose head direction exactly repeats the previous row (about 25% of rows).
**Rejected:** keeping them as measurements.
**Why:** the files are written at the eye tracker's rate (about 120 Hz), but the head pose
appears to update once per rendered frame (90 Hz on this headset), so every fourth row or so
repeats the last pose. That is our reading of the data, not something the paper states. A
filter fed a repeat believes the head paused, then sees a jump: on the first run this showed
as a sawtooth in the Kalman prediction. A real tracker knows when a new pose arrives, so
scoring on fresh samples only is the fair setting. All predictors are scored on the same
samples either way.
