#include "eyeahead/detector.hpp"

namespace eyeahead {

FaceEyeDetector::FaceEyeDetector(const std::string& onnx_path, float score_threshold)
    : net_(cv::FaceDetectorYN::create(onnx_path, "", cv::Size(320, 320), score_threshold)) {}

std::optional<Detection> FaceEyeDetector::Detect(const cv::Mat& bgr) {
  if (bgr.size() != input_size_) {
    net_->setInputSize(bgr.size());
    input_size_ = bgr.size();
  }
  cv::Mat faces;
  net_->detect(bgr, faces);
  if (faces.empty()) return std::nullopt;
  // One row per face: box (x, y, w, h), right eye, left eye, nose, mouth corners, score.
  int best = 0;
  for (int i = 1; i < faces.rows; ++i) {
    if (faces.at<float>(i, 14) > faces.at<float>(best, 14)) best = i;
  }
  const float* r = faces.ptr<float>(best);
  Detection d;
  d.face = cv::Rect2f(r[0], r[1], r[2], r[3]);
  d.score = r[14];
  const bool swap = r[4] > r[6];
  const float ua = swap ? r[6] : r[4], va = swap ? r[7] : r[5];
  const float ub = swap ? r[4] : r[6], vb = swap ? r[5] : r[7];
  d.eyes << ua, va, ub, vb;
  return d;
}

}  // namespace eyeahead
