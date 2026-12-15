// Pinhole camera model: project 3D points (mm, camera frame) to pixels.
#pragma once

#include <Eigen/Dense>

namespace eyeahead {

// Camera frame: x right, y down, z forward (OpenCV convention). Units: millimetres, pixels.
struct Intrinsics {
  double fx = 0.0;  // focal length in pixels, horizontal
  double fy = 0.0;  // focal length in pixels, vertical
  double cx = 0.0;  // principal point, pixels
  double cy = 0.0;

  // Approximate intrinsics from the image size and horizontal field of view, assuming square
  // pixels and a centred principal point. Used when a camera has not been calibrated.
  static Intrinsics FromHorizontalFov(int width_px, int height_px, double hfov_deg);

  Eigen::Vector2d Project(const Eigen::Vector3d& p_mm) const;
};

}  // namespace eyeahead
