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
