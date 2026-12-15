#include <gtest/gtest.h>

#include "eyeahead/camera.hpp"

using eyeahead::Intrinsics;

TEST(Camera, FovGivesExpectedFocalLength) {
  const Intrinsics c = Intrinsics::FromHorizontalFov(1280, 720, 90.0);
  EXPECT_NEAR(c.fx, 640.0, 1e-9);
  EXPECT_NEAR(c.cx, 639.5, 1e-9);
}

TEST(Camera, ProjectsCentreAndEdge) {
  const Intrinsics c = Intrinsics::FromHorizontalFov(1280, 720, 90.0);
  const Eigen::Vector2d centre = c.Project({0, 0, 500});
  EXPECT_NEAR(centre.x(), c.cx, 1e-9);
  // A point at 45 degrees lands at the image edge for a 90 degree field of view.
  EXPECT_NEAR(c.Project({500, 0, 500}).x(), c.cx + 640.0, 1e-9);
}

TEST(Camera, RejectsPointsBehind) {
  const Intrinsics c = Intrinsics::FromHorizontalFov(640, 480, 60.0);
  EXPECT_THROW(c.Project({0, 0, -1}), std::domain_error);
  EXPECT_THROW(Intrinsics::FromHorizontalFov(0, 480, 60.0), std::invalid_argument);
}
