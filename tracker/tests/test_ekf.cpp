#include <cmath>
#include <random>

#include <gtest/gtest.h>

#include "eyeahead/ekf.hpp"

using eyeahead::EkfConfig;
using eyeahead::EyeEkf;
using eyeahead::EyePixels;
using eyeahead::Intrinsics;

namespace {

EkfConfig Config() {
  EkfConfig c;
  c.camera = Intrinsics::FromHorizontalFov(1280, 720, 70.0);
  c.pixel_std = 1.0;
  c.accel_psd = 1e5;
  return c;
}

// A smooth head path in front of a dashboard camera: sways laterally and in depth.
Eigen::Vector3d Truth(double t) {
  return {40.0 * std::sin(1.3 * t), 15.0 * std::sin(0.7 * t + 1.0), 650.0 + 30.0 * std::sin(0.9 * t)};
}

EyePixels Pixels(const EyeEkf& f, const Eigen::Vector3d& p) {
  EyeEkf::State s = EyeEkf::State::Zero();
  s.head<3>() = p;
  return f.Measure(s);
}

}  // namespace

TEST(Ekf, InitializeRecoversPositionFromNoiseFreePixels) {
  EyeEkf f(Config());
  const Eigen::Vector3d p{20.0, -10.0, 600.0};
  f.Initialize(Pixels(f, p), 0.0);
  EXPECT_LT((f.state().head<3>() - p).norm(), 1e-6);
}

TEST(Ekf, JacobianMatchesFiniteDifferences) {
  EyeEkf f(Config());
  EyeEkf::State x;
  x << 25.0, -12.0, 640.0, 10.0, 5.0, -3.0;
  const auto H = f.MeasurementJacobian(x);
  for (int j = 0; j < 6; ++j) {
    EyeEkf::State dx = EyeEkf::State::Zero();
    dx(j) = 1e-4;
    const EyePixels num = (f.Measure(x + dx) - f.Measure(x - dx)) / 2e-4;
    for (int i = 0; i < 4; ++i) EXPECT_NEAR(H(i, j), num(i), 1e-6) << i << "," << j;
  }
}

TEST(Ekf, TracksAndPredictsBetterThanLastMeasurement) {
  EyeEkf f(Config());
  std::mt19937 rng(0);
  std::normal_distribution<double> noise(0.0, 1.0);
  const double dt = 1.0 / 60.0, horizon = 0.04;
  double err_pred = 0.0, err_last = 0.0;
  int n = 0;
  for (int i = 0; i < 600; ++i) {
    const double t = i * dt;
    EyePixels z = Pixels(f, Truth(t));
    for (int k = 0; k < 4; ++k) z(k) += noise(rng);
    if (!f.initialized()) {
      f.Initialize(z, t);
      continue;
    }
    EXPECT_TRUE(f.Update(z, t));
    if (i < 120) continue;  // let it converge
    const Eigen::Vector3d future = Truth(t + horizon);
    err_pred += (f.PredictPosition(horizon) - future).norm();
    // Baseline: no filtering, no prediction: the position triangulated from this frame alone.
    EyeEkf raw(Config());
    raw.Initialize(z, t);
    err_last += (raw.state().head<3>() - future).norm();
    ++n;
  }
  err_pred /= n;
  err_last /= n;
  EXPECT_LT(err_pred, err_last);
  EXPECT_LT(err_pred, 0.7 * err_last);
}

TEST(Ekf, GateRejectsAJump) {
  EyeEkf f(Config());
  const Eigen::Vector3d p{0.0, 0.0, 650.0};
  f.Initialize(Pixels(f, p), 0.0);
  for (int i = 1; i <= 30; ++i) ASSERT_TRUE(f.Update(Pixels(f, p), i / 60.0));
  EyePixels jump = Pixels(f, p);
  jump(0) += 80.0;
  jump(2) += 80.0;  // both eyes jump 80 px: a misdetection, not head motion
  EXPECT_FALSE(f.Update(jump, 31 / 60.0));
  EXPECT_GT(f.last_nis(), Config().gate_chi2);
}

TEST(Ekf, RejectsBadInput) {
  EyeEkf f(Config());
  EXPECT_THROW(f.PredictTo(0.1), std::logic_error);
  EyePixels backwards;
  backwards << 700, 360, 600, 360;
  EXPECT_THROW(f.Initialize(backwards, 0.0), std::invalid_argument);
  const Eigen::Vector3d p{0.0, 0.0, 650.0};
  f.Initialize(Pixels(f, p), 1.0);
  EXPECT_THROW(f.PredictTo(0.5), std::invalid_argument);
}
