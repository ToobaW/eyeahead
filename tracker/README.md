# Real-time tracker (Phase 4)

C++17 eye tracker: OpenCV's YuNet face detector finds both eye centres in each frame, and an
extended Kalman filter turns them into a smoothed 3D eye position (millimetres, camera frame)
plus a prediction some milliseconds ahead.

```
camera frame -> YuNet (face box + 5 landmarks) -> eye pixels -> EKF (3D position, velocity) -> prediction
```

Why an *extended* filter: the state is the 3D eye midpoint, but the camera measures pixels.
Projection divides by depth, so the measurement model is nonlinear, and the EKF linearises it
each frame. Depth comes from how far apart the eyes appear (assumed 63 mm apart), which is
why depth is much noisier than lateral position. Design choices: `docs/decisions.md`.

## Build and test (WSL Ubuntu)

```bash
sudo apt install cmake ninja-build g++ libeigen3-dev libgtest-dev libopencv-dev
cmake -S tracker -B tracker/build -G Ninja
cmake --build tracker/build
ctest --test-dir tracker/build --output-on-failure
```

The filter and camera model need only Eigen; `-DEYEAHEAD_BUILD_APPS=OFF` skips OpenCV.

## Run on a video

```bash
tracker/scripts/get_model.sh   # downloads the YuNet model (MIT licence) into tracker/models/
tracker/build/eyeahead_track --model tracker/models/face_detection_yunet_2023mar.onnx \
    --input my_recording.mp4 --out eyes.csv --horizon-ms 40 --overlay overlay.mp4
```

`--input 0` uses the first camera. Without calibration the camera is modelled from its field
of view (`--hfov-deg`, default 70); absolute depth is only as good as that guess and the
63 mm eye spacing, so compare motion and prediction error, not absolute distance.
