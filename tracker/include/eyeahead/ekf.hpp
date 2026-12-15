// Extended Kalman filter that tracks the 3D eye midpoint from the two eyes' pixel positions.
#pragma once

#include <Eigen/Dense>

#include "eyeahead/camera.hpp"

namespace eyeahead {

// Pixel positions of both eyes in one frame, ordered by image x: (u_a, v_a, u_b, v_b) with
// u_a < u_b. Ordering by image position avoids depending on which eye is the viewer's left.
using EyePixels = Eigen::Vector4d;

struct EkfConfig {
  Intrinsics camera;
  double ipd_mm = 63.0;              // assumed interpupillary distance
  double accel_psd = 1e6;            // white-acceleration noise, mm^2/s^3
  double pixel_std = 1.5;            // landmark noise, pixels
  double init_vel_std_mm_s = 300.0;  // uncertainty of the first velocity guess
  double gate_chi2 = 18.47;          // reject a measurement above this (chi-square, 4 dof, 99.9%)
};

// State: eye midpoint position (mm) and velocity (mm/s) in the camera frame. Both eyes are
// modelled as the midpoint +- ipd/2 along camera x: head yaw and roll are ignored, which a
// driver facing a dashboard camera approximately satisfies (see docs/decisions.md).
//
// The measurement model is a perspective projection, so it is nonlinear in depth: that is why
// this is an extended, not a linear, Kalman filter. Depth is observable through the pixel
// distance between the eyes.
class EyeEkf {
 public:
  using State = Eigen::Matrix<double, 6, 1>;
  using Cov = Eigen::Matrix<double, 6, 6>;

  explicit EyeEkf(EkfConfig config);

  bool initialized() const { return initialized_; }

  // Start from one measurement: depth from the eyes' pixel spacing, zero velocity.
  void Initialize(const EyePixels& z, double t_s);

  // Propagate to time t_s (no measurement). Times must not go backwards.
  void PredictTo(double t_s);

  // Propagate to t_s and fuse a measurement. Returns false (and skips the update) if the
  // measurement fails the gate, for example a landmark jump from a misdetection.
  bool Update(const EyePixels& z, double t_s);

  // Extrapolated eye midpoint `horizon_s` after the filter's current time.
  Eigen::Vector3d PredictPosition(double horizon_s) const;

  // Expected measurement and its Jacobian with respect to the state, at state x.
  EyePixels Measure(const State& x) const;
  Eigen::Matrix<double, 4, 6> MeasurementJacobian(const State& x) const;

  const State& state() const { return x_; }
  const Cov& covariance() const { return P_; }
  double time_s() const { return t_s_; }
  double last_nis() const { return last_nis_; }

 private:
  EkfConfig config_;
  State x_ = State::Zero();
  Cov P_ = Cov::Identity();
  double t_s_ = 0.0;
  double last_nis_ = 0.0;
  bool initialized_ = false;
};

}  // namespace eyeahead
