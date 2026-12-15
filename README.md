# EyeAhead

Predictive eye tracking for eye-tracked 3D and light field head-up displays.

An eye-tracked 3D display steers each view to where it thinks the viewer's eyes are. The camera,
tracker and renderer add latency, so the image is drawn for where the eyes *were*. When the head
moves, the wrong view leaks into each eye (crosstalk). EyeAhead predicts where the eyes will be
20 to 60 ms ahead and measures how much that helps.

Status: Phase 1 (prediction core) and Phase 2 (crosstalk simulator) done. Phases 3 to 5
(vehicle-aware study on DriveMotion, C++ tracker, shipping) are in progress.

## Phase 1: how well can eye position be predicted?

Trained on 18 people and tested on 7 different people (680k test samples) from a public VR
head-and-eye dataset. Error is the distance between the predicted and the true eye position.

| Predictor | 20 ms | 40 ms | 60 ms |
|---|---:|---:|---:|
| No prediction (render for the last measurement) | 1.13 mm | 2.30 mm | 3.38 mm |
| Constant-velocity Kalman filter | 0.34 mm | 0.61 mm | 1.00 mm |
| One Euro filter + derivative | 0.37 mm | 0.63 mm | 1.03 mm |
| Temporal CNN (about 7k parameters) | **0.21 mm** | **0.43 mm** | **0.71 mm** |

Mean error, held-out participants. Full table (median, 95th percentile, lag, jitter, per task):
[docs/results/phase1_prediction.md](docs/results/phase1_prediction.md).

![Mean and 95th-percentile error by horizon](docs/results/phase1_error_by_horizon.png)

What the numbers say:
- Any of the predictors removes about two thirds of the no-prediction error at every horizon;
  the small CNN removes about four fifths.
- The two filters are almost tied once both are tuned on data. Tuning switched off One Euro's
  speed adaptation (beta = 0), so here it acts as a fixed low-pass filter.
- Fast head turns in the search tasks are about 2.5 to 3 times harder than smooth pursuit,
  for every predictor.
- Prediction costs smoothness: every predictor's output jitters more than the raw measurements,
  because extrapolation amplifies noise. The CNN jitters least at 40 and 60 ms, but not at 20 ms.

![Error at 40 ms by task](docs/results/phase1_error_by_task_40ms.png)

![Example: predicting 40 ms ahead](docs/results/phase1_example_trace_40ms.png)

**Limits, stated plainly.** The dataset records head rotation only, with no head translation, so
eye position is computed from rotation with an assumed neck-pivot geometry
([docs/decisions.md](docs/decisions.md)). Real seated sway is missing, so these errors are
lower than a real HUD would see; the ranking of predictors is the result to trust, not the
absolute millimetres. Phase 3 tests prediction on real driver head motion.

Reproduce (about 8 minutes on a laptop CPU, seed 0):

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e . --no-deps
# download the dataset into data/vr_head_eye/ (see data/README.md), then:
python benchmarks/phase1_prediction.py --data data/vr_head_eye --out docs/results
```

## Phase 2: does better prediction mean less visible crosstalk?

A viewing-zone model turns each frame's eye-position error into the crosstalk the viewer would
see: none inside a sweet spot, then rising as the eye drifts towards the neighbouring view
([details](docs/decisions.md)). Display parameters are not public for any product, so the
example display below is illustrative and the plot sweeps how forgiving the display is.

![Viewing-zone model](docs/results/phase2_viewing_zone_model.png)

Share of frames with visible crosstalk on the example display (sweet spot ±1 mm), held-out
participants, prediction horizon equal to system latency:

| Predictor | 20 ms | 40 ms | 60 ms |
|---|---:|---:|---:|
| No prediction | 15.8% | 34.5% | 46.5% |
| Constant-velocity Kalman | 2.2% | 6.4% | 12.9% |
| One Euro filter | 3.0% | 6.8% | 13.6% |
| Temporal CNN | **0.6%** | **2.7%** | **7.1%** |

![Ghosted frames vs display tolerance at 40 ms](docs/results/phase2_visible_vs_tolerance_40ms.png)

What it says:
- At 40 ms latency, keeping ghosted frames under 1% needs a sweet spot of about ±9.75 mm with no
  prediction, ±2.75 mm with either filter and ±1.75 mm with the CNN. Prediction lets the same
  latency work on a far less forgiving (denser, sharper) display.
- The filters ghost fewer frames but in more, shorter episodes than no prediction at 40 and
  60 ms (240 vs 118 episodes a minute at 40 ms): their jitter shows up as flicker. The CNN has
  fewer episodes than the filters at every latency.

Full table: [docs/results/phase2_crosstalk.md](docs/results/phase2_crosstalk.md). Reproduce
with `python benchmarks/phase2_crosstalk.py --data data/vr_head_eye --out docs/results`
(about 5 minutes).

## Layout

```
eyeahead/data/       dataset loaders           eyeahead/predict/   Kalman, One Euro, CNN
eyeahead/metrics.py  error, jitter, added lag  eyeahead/geometry.py head rotation -> eye position
eyeahead/crosstalk/  viewing-zone crosstalk model
benchmarks/          scripts behind every number and plot in this README
docs/decisions.md    every non-obvious design choice, with what was rejected and why
```

## Data and citations

- Rubow, C., Tsai, C.-H., Brewer, E., Mattson, C., Brown, D. S. & Zhang, H. A dataset of
  paired head and eye movements during visual tasks in virtual environments. *Scientific Data*
  11, 1328 (2024). doi:10.1038/s41597-024-04184-1. Data: doi:10.6084/m9.figshare.25749378.v5
  (CC BY 4.0).
- Casiez, G., Roussel, N. & Vogel, D. 1€ filter: a simple speed-based low-pass filter for noisy
  input in interactive systems. *CHI* (2012).

Dataset files are never committed. See [data/README.md](data/README.md) for sources, licences
and download steps.

## Licence

MIT, see [LICENSE](LICENSE).
