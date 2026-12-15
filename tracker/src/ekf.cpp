#include "eyeahead/ekf.hpp"

#include <cmath>
#include <stdexcept>

namespace eyeahead {

EyeEkf::EyeEkf(EkfConfig config) : config_(config) {
  if (config_.camera.fx <= 0.0 || config_.camera.fy <= 0.0) {
    throw std::invalid_argument("camera focal lengths must be positive");
  }
}

void EyeEkf::Initialize(const EyePixels& z, double t_s) {
  const double du = z(2) - z(0);
  if (du <= 0.0) {
    throw std::invalid_argument("eyes must be ordered by image x with positive spacing");
  }
  const Intrinsics& c = config_.camera;
  const double depth = c.fx * config_.ipd_mm / du;
  const double u_mid = 0.5 * (z(0) + z(2));
  const double v_mid = 0.5 * (z(1) + z(3));
  x_.setZero();
  x_(0) = (u_mid - c.cx) * depth / c.fx;
  x_(1) = (v_mid - c.cy) * depth / c.fy;
  x_(2) = depth;
  // Position uncertainty from pixel noise: laterally it scales with depth / f; in depth it is
  // depth^2 / (f * ipd) times the noise in the eyes' spacing.
  const double s_lat = config_.pixel_std * depth / c.fx;
  const double s_depth = std::sqrt(2.0) * config_.pixel_std * depth * depth / (c.fx * config_.ipd_mm);
  const double v2 = config_.init_vel_std_mm_s * config_.init_vel_std_mm_s;
  P_.setZero();
  P_.diagonal() << s_lat * s_lat, s_lat * s_lat, s_depth * s_depth, v2, v2, v2;
  t_s_ = t_s;
  initialized_ = true;
}

void EyeEkf::PredictTo(double t_s) {
  if (!initialized_) throw std::logic_error("PredictTo before Initialize");
  const double dt = t_s - t_s_;
  if (dt < 0.0) throw std::invalid_argument("time went backwards");
  if (dt == 0.0) return;
  Cov F = Cov::Identity();
  F.topRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * dt;
  const double q = config_.accel_psd;
  Cov Q = Cov::Zero();
  Q.topLeftCorner<3, 3>() = Eigen::Matrix3d::Identity() * q * dt * dt * dt / 3.0;
  Q.topRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * q * dt * dt / 2.0;
  Q.bottomLeftCorner<3, 3>() = Q.topRightCorner<3, 3>();
  Q.bottomRightCorner<3, 3>() = Eigen::Matrix3d::Identity() * q * dt;
  x_ = F * x_;
  P_ = F * P_ * F.transpose() + Q;
  t_s_ = t_s;
}

EyePixels EyeEkf::Measure(const State& x) const {
  const Intrinsics& c = config_.camera;
  const double h = 0.5 * config_.ipd_mm;
  const Eigen::Vector2d a = c.Project({x(0) - h, x(1), x(2)});
  const Eigen::Vector2d b = c.Project({x(0) + h, x(1), x(2)});
  return {a.x(), a.y(), b.x(), b.y()};
}

Eigen::Matrix<double, 4, 6> EyeEkf::MeasurementJacobian(const State& x) const {
  const Intrinsics& c = config_.camera;
  const double h = 0.5 * config_.ipd_mm;
  const double Z = x(2);
  Eigen::Matrix<double, 4, 6> H = Eigen::Matrix<double, 4, 6>::Zero();
  // u = fx * (X +- h) / Z + cx ;  v = fy * Y / Z + cy
  const double xa = x(0) - h;
  const double xb = x(0) + h;
  H(0, 0) = c.fx / Z;
  H(0, 2) = -c.fx * xa / (Z * Z);
  H(1, 1) = c.fy / Z;
  H(1, 2) = -c.fy * x(1) / (Z * Z);
  H(2, 0) = c.fx / Z;
  H(2, 2) = -c.fx * xb / (Z * Z);
  H(3, 1) = c.fy / Z;
  H(3, 2) = -c.fy * x(1) / (Z * Z);
  return H;
}

bool EyeEkf::Update(const EyePixels& z, double t_s) {
  PredictTo(t_s);
  const Eigen::Matrix<double, 4, 6> H = MeasurementJacobian(x_);
  const Eigen::Matrix4d R = Eigen::Matrix4d::Identity() * config_.pixel_std * config_.pixel_std;
  const EyePixels innovation = z - Measure(x_);
  const Eigen::Matrix4d S = H * P_ * H.transpose() + R;
  const Eigen::LDLT<Eigen::Matrix4d> S_ldlt(S);
  last_nis_ = innovation.dot(S_ldlt.solve(innovation));
  if (last_nis_ > config_.gate_chi2) return false;
  const Eigen::Matrix<double, 6, 4> K = P_ * H.transpose() * S_ldlt.solve(Eigen::Matrix4d::Identity());
  x_ += K * innovation;
  // Joseph form keeps P symmetric and positive semi-definite despite rounding.
  const Cov I_KH = Cov::Identity() - K * H;
  P_ = I_KH * P_ * I_KH.transpose() + K * R * K.transpose();
  return true;
}

Eigen::Vector3d EyeEkf::PredictPosition(double horizon_s) const {
  return x_.head<3>() + x_.tail<3>() * horizon_s;
}

}  // namespace eyeahead
