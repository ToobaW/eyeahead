#include "eyeahead/camera.hpp"

#include <cmath>
#include <stdexcept>

namespace eyeahead {

Intrinsics Intrinsics::FromHorizontalFov(int width_px, int height_px, double hfov_deg) {
  if (width_px <= 0 || height_px <= 0 || hfov_deg <= 0.0 || hfov_deg >= 180.0) {
    throw std::invalid_argument("invalid image size or field of view");
  }
  const double f = 0.5 * width_px / std::tan(0.5 * hfov_deg * M_PI / 180.0);
  return Intrinsics{f, f, 0.5 * (width_px - 1), 0.5 * (height_px - 1)};
}

Eigen::Vector2d Intrinsics::Project(const Eigen::Vector3d& p_mm) const {
  if (p_mm.z() <= 0.0) {
    throw std::domain_error("point is behind the camera");
  }
  return {fx * p_mm.x() / p_mm.z() + cx, fy * p_mm.y() / p_mm.z() + cy};
}

}  // namespace eyeahead
