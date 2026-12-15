// Face and eye landmark detection with OpenCV's YuNet face detector.
#pragma once

#include <optional>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/objdetect.hpp>

#include "eyeahead/ekf.hpp"

namespace eyeahead {

struct Detection {
  cv::Rect2f face;
  EyePixels eyes;  // ordered by image x, as the filter expects
  float score = 0.f;
};

// Wraps cv::FaceDetectorYN. YuNet returns a face box and five landmarks, two of which are the
// eye centres, in one small network that runs in real time on a laptop CPU.
class FaceEyeDetector {
 public:
  explicit FaceEyeDetector(const std::string& onnx_path, float score_threshold = 0.8f);

  // The highest-scoring face in the frame, or nothing if no face passes the threshold.
  std::optional<Detection> Detect(const cv::Mat& bgr);

 private:
  cv::Ptr<cv::FaceDetectorYN> net_;
  cv::Size input_size_{0, 0};
};

}  // namespace eyeahead
