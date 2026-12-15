// Track the eyes in a video file or camera, filter them with the EKF and predict ahead.
//
// Writes one CSV row per frame. Usage:
//   eyeahead_track --model face_detection_yunet_2023mar.onnx --input video.mp4 --out eyes.csv
//                  [--horizon-ms 40] [--hfov-deg 70] [--ipd-mm 63] [--overlay overlay.mp4]
// --input may be a camera index such as 0.

#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "eyeahead/detector.hpp"
#include "eyeahead/ekf.hpp"

namespace {

std::map<std::string, std::string> ParseArgs(int argc, char** argv) {
  std::map<std::string, std::string> args{
      {"--horizon-ms", "40"}, {"--hfov-deg", "70"}, {"--ipd-mm", "63"}, {"--overlay", ""}};
  for (int i = 1; i + 1 < argc; i += 2) args[argv[i]] = argv[i + 1];
  for (const char* key : {"--model", "--input", "--out"}) {
    if (!args.count(key)) {
      std::cerr << "missing " << key << "\n";
      std::exit(2);
    }
  }
  return args;
}

bool IsCameraIndex(const std::string& s) {
  return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

}  // namespace

int main(int argc, char** argv) {
  auto args = ParseArgs(argc, argv);
  const std::string input = args["--input"];
  cv::VideoCapture cap = IsCameraIndex(input) ? cv::VideoCapture(std::stoi(input)) : cv::VideoCapture(input);
  if (!cap.isOpened()) {
    std::cerr << "cannot open " << input << "\n";
    return 1;
  }
  const bool live = IsCameraIndex(input);
  const int width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  const int height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  const double fps = cap.get(cv::CAP_PROP_FPS) > 0 ? cap.get(cv::CAP_PROP_FPS) : 30.0;

  eyeahead::EkfConfig cfg;
  cfg.camera = eyeahead::Intrinsics::FromHorizontalFov(width, height, std::stod(args["--hfov-deg"]));
  cfg.ipd_mm = std::stod(args["--ipd-mm"]);
  eyeahead::EyeEkf ekf(cfg);
  eyeahead::FaceEyeDetector detector(args["--model"]);
  const double horizon_s = std::stod(args["--horizon-ms"]) / 1000.0;

  cv::VideoWriter overlay;
  if (!args["--overlay"].empty()) {
    overlay.open(args["--overlay"], cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, {width, height});
  }
  std::ofstream out(args["--out"]);
  out << "frame,t_ms,detected,accepted,u_a,v_a,u_b,v_b,x_mm,y_mm,z_mm,pred_x_mm,pred_y_mm,"
         "pred_z_mm,detect_ms\n";

  const auto start = std::chrono::steady_clock::now();
  cv::Mat frame;
  for (int i = 0; cap.read(frame); ++i) {
    // Video files: timestamps from the container; cameras: arrival time.
    const double t_s = live ? std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                            : i / fps;
    const auto t0 = std::chrono::steady_clock::now();
    const auto det = detector.Detect(frame);
    const double detect_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    bool accepted = false;
    if (det && !ekf.initialized()) {
      ekf.Initialize(det->eyes, t_s);
      accepted = true;
    } else if (det) {
      accepted = ekf.Update(det->eyes, t_s);
    } else if (ekf.initialized()) {
      ekf.PredictTo(t_s);
    }
    out << i << "," << static_cast<long long>(t_s * 1000.0 + 0.5) << "," << (det ? 1 : 0) << "," << (accepted ? 1 : 0);
    if (det) {
      out << "," << det->eyes(0) << "," << det->eyes(1) << "," << det->eyes(2) << "," << det->eyes(3);
    } else {
      out << ",,,,";
    }
    if (ekf.initialized()) {
      const Eigen::Vector3d p = ekf.state().head<3>();
      const Eigen::Vector3d q = ekf.PredictPosition(horizon_s);
      out << "," << p.x() << "," << p.y() << "," << p.z() << "," << q.x() << "," << q.y() << "," << q.z();
    } else {
      out << ",,,,,,";
    }
    out << "," << detect_ms << "\n";

    if (overlay.isOpened()) {
      if (det) {
        cv::rectangle(frame, det->face, {0, 200, 0}, 2);
        cv::circle(frame, {static_cast<int>(det->eyes(0)), static_cast<int>(det->eyes(1))}, 3, {0, 0, 255}, -1);
        cv::circle(frame, {static_cast<int>(det->eyes(2)), static_cast<int>(det->eyes(3))}, 3, {0, 0, 255}, -1);
      }
      if (ekf.initialized()) {
        const Eigen::Vector3d q = ekf.PredictPosition(horizon_s);
        const Eigen::Vector2d px = cfg.camera.Project(q);
        cv::drawMarker(frame, {static_cast<int>(px.x()), static_cast<int>(px.y())}, {255, 160, 0},
                       cv::MARKER_CROSS, 18, 2);
      }
      overlay.write(frame);
    }
  }
  return 0;
}
