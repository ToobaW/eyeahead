#!/usr/bin/env bash
# Download OpenCV's YuNet face detector (MIT licence, from the opencv_zoo repository) into
# tracker/models/. The model is not committed.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$here/models"
url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
curl -fL --retry 3 -o "$here/models/face_detection_yunet_2023mar.onnx" "$url"
echo "saved $here/models/face_detection_yunet_2023mar.onnx"
