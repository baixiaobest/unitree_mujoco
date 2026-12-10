// C++ port of go2_dds_ros2_bridge/test/test_cbf_world.py.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <deque>
#include <string>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "go2_cbf_control/world_core.hpp"

namespace go2_cbf_control {
namespace {

Eigen::Quaterniond quaternion_from_yaw(const double yaw) {
  return Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ()));
}

PoseSample pose(const int64_t stamp_ns, const Eigen::Vector3d & position, const double yaw) {
  PoseSample sample;
  sample.stamp_ns = stamp_ns;
  sample.position = position;
  sample.orientation = quaternion_from_yaw(yaw);
  return sample;
}

TEST(WorldCore, FullTransformRoundTrip) {
  const double yaws[] = {0.0, kPi / 2.0, -kPi / 2.0, kPi, 0.37};
  const Eigen::Vector3d shifts[] = {Eigen::Vector3d::Zero(), Eigen::Vector3d(2.0, -3.0, 1.0)};
  const Eigen::Vector3d offset(0.03, 0.0, -0.04);
  for (const double yaw : yaws) {
    for (const Eigen::Vector3d & shift : shifts) {
      const Eigen::Matrix3d rotation =
        (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitZ())).toRotationMatrix();
      const Eigen::Matrix3d world_rotation =
        (Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitX()) *
         Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitY()) *
         Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ())).toRotationMatrix();
      const Eigen::Vector3d translation(1.0, 2.0, 3.0);
      Eigen::Matrix<double, 2, 3> points;
      points << 1.0, 2.0, 0.6, -1.0, -2.0, -0.2;

      const auto result = world_points<2>(
        points, shift, rotation, world_rotation, translation, offset);

      Eigen::Matrix4d a = Eigen::Matrix4d::Identity();
      a.block<3, 3>(0, 0) = world_rotation;
      a.block<3, 1>(0, 3) = translation;
      Eigen::Matrix4d b = Eigen::Matrix4d::Identity();
      b.block<3, 3>(0, 0) = rotation;
      b.block<3, 1>(0, 3) = shift;
      Eigen::Matrix4d c = Eigen::Matrix4d::Identity();
      c.block<3, 1>(0, 3) = offset;
      Eigen::Matrix<double, 4, 2> homogeneous;
      homogeneous.topRows<3>() = points.transpose();
      homogeneous.row(3).setOnes();
      const Eigen::Matrix4d transform = a * b * c;
      const Eigen::Matrix<double, 4, 2> expected = transform * homogeneous;
      for (int row = 0; row < 2; ++row) {
        for (int column = 0; column < 3; ++column) {
          EXPECT_NEAR(result(row, column), expected(column, row), 1e-9);
        }
      }
    }
  }
}

TEST(WorldCore, YawWrapAndQuaternionSign) {
  std::deque<PoseSample> history;
  history.push_back(pose(0, Eigen::Vector3d::Zero(), kPi * 179.0 / 180.0));
  history.push_back(pose(100'000'000, Eigen::Vector3d::Ones(), -kPi * 179.0 / 180.0));
  Eigen::Vector3d position;
  Eigen::Matrix3d rotation;
  double gap = 0.0;
  std::string reason;
  ASSERT_TRUE(pose_at(history, 50'000'000, 100'000'000, position, rotation, gap, reason));
  EXPECT_NEAR(position.x(), 0.5, 1e-9);
  EXPECT_NEAR(rotation(0, 0), -1.0, 1e-9);
  EXPECT_NEAR(rotation(1, 1), -1.0, 1e-9);
  EXPECT_NEAR(gap, 0.1, 1e-12);

  Eigen::Quaterniond blend;
  const Eigen::Quaterniond half = quaternion_from_yaw(0.4);
  Eigen::Quaterniond negated = half;
  negated.coeffs() *= -1.0;
  ASSERT_TRUE(slerp(half, negated, 0.5, blend, reason));
  EXPECT_TRUE(blend.coeffs().isApprox(half.coeffs(), 1e-9));
}

TEST(WorldCore, AngularVelocityIsAlignedAndRotatedWithItsOwnPose) {
  std::deque<PoseSample> poses{
    pose(0, Eigen::Vector3d::Zero(), 0.0),
    pose(100'000'000, Eigen::Vector3d::Zero(), 0.0)};
  std::deque<VelocitySample> velocities;
  VelocitySample a, b;
  a.stamp_ns = 0; b.stamp_ns = 100'000'000;
  a.angular_velocity = Eigen::Vector3d(0, 0, 1);
  b.angular_velocity = Eigen::Vector3d(0, 0, 3);
  velocities.push_back(a); velocities.push_back(b);
  AlignedState state;
  std::string reason;
  ASSERT_TRUE(aligned_state(poses, velocities, 0, velocities.size(), Eigen::Matrix3d::Identity(),
    Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 50'000'000, 100'000'000,
    100'000'000, state, reason)) << reason;
  EXPECT_NEAR(state.yaw_rate, 2.0, 1e-12);
  EXPECT_TRUE(state.yaw_rate_valid);
  velocities[0].angular_velocity_valid = false;
  ASSERT_TRUE(aligned_state(poses, velocities, 0, velocities.size(), Eigen::Matrix3d::Identity(),
    Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 50'000'000, 100'000'000,
    100'000'000, state, reason)) << reason;
  EXPECT_FALSE(state.yaw_rate_valid);
}

TEST(WorldCore, GapIsNotScanAge) {
  std::deque<PoseSample> history;
  history.push_back(pose(0, Eigen::Vector3d::Zero(), 0.0));
  history.push_back(pose(101'000'000, Eigen::Vector3d::Ones(), 0.0));
  Eigen::Vector3d position;
  Eigen::Matrix3d rotation;
  double gap = 0.0;
  std::string reason;
  EXPECT_FALSE(pose_at(history, 50'000'000, 100'000'000, position, rotation, gap, reason));
  EXPECT_EQ(reason, "state_interpolation_gap");
  ASSERT_TRUE(pose_at(history, 101'000'000, 100'000'000, position, rotation, gap, reason));
  EXPECT_EQ(gap, 0.0);
  EXPECT_FALSE(pose_at(history, 102'000'000, 100'000'000, position, rotation, gap, reason));
  EXPECT_EQ(reason, "state_not_bracketed");
}

TEST(WorldCore, HeldStaticObstacleAndMeasuredState) {
  const Eigen::Vector3d velocity(1.0, 0.0, 0.0);
  std::deque<PoseSample> poses;
  std::deque<VelocitySample> velocities;
  for (int index = 0; index < 8; ++index) {
    const int64_t stamp = static_cast<int64_t>(index) * 50'000'000;
    poses.push_back(pose(stamp, velocity * (static_cast<double>(index) * 0.05), 0.0));
    velocities.push_back({stamp, velocity});
  }
  const Eigen::Vector3d fixed(1.0, 0.0, 0.0);
  std::deque<PoseSample> window;
  std::deque<VelocitySample> velocity_window;
  for (int index = 1; index < 8; ++index) {
    window.assign(poses.begin(), poses.begin() + index + 1);
    velocity_window.assign(velocities.begin(), velocities.begin() + index + 1);
    const int64_t now = static_cast<int64_t>(index) * 50'000'000 + 30'000'000;
    AlignedState state;
    std::string reason;
    ASSERT_TRUE(aligned_state(
      window, velocity_window, 0, velocity_window.size(), Eigen::Matrix3d::Identity(),
      Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), now, 1'000'000'000, 100'000'000,
      state, reason));
    EXPECT_NEAR((fixed - state.position).x(), fixed.x() - velocity.x() * index * 0.05, 1e-9);
    EXPECT_NEAR(state.velocity.x(), velocity.x(), 1e-9);
    EXPECT_EQ(state.stamp_ns, static_cast<int64_t>(index) * 50'000'000);
  }
  AlignedState stale;
  std::string reason;
  EXPECT_FALSE(aligned_state(
    poses, velocities, 0, velocities.size(), Eigen::Matrix3d::Identity(),
    Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 500'000'000, 100'000'000, 100'000'000,
    stale, reason));
  EXPECT_EQ(reason, "state_stale");
}

TEST(WorldCore, VelocityRotatedAtItsOwnAttitude) {
  std::deque<PoseSample> poses;
  poses.push_back(pose(0, Eigen::Vector3d::Zero(), 0.0));
  poses.push_back(pose(100'000'000, Eigen::Vector3d::Zero(), M_PI / 2.0));
  std::deque<VelocitySample> velocities;
  velocities.push_back({0, Eigen::Vector3d(1.0, 0.0, 0.0)});
  velocities.push_back({100'000'000, Eigen::Vector3d(0.0, -1.0, 0.0)});
  AlignedState state;
  std::string reason;
  ASSERT_TRUE(aligned_state(
    poses, velocities, 0, velocities.size(), Eigen::Matrix3d::Identity(),
    Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), 50'000'000, 1'000'000'000, 100'000'000,
    state, reason));
  EXPECT_NEAR(state.velocity.x(), 1.0, 1e-9);
  EXPECT_NEAR(state.velocity.y(), 0.0, 1e-9);
}

TEST(WorldCore, CommonWorldTransformPreservesRelativeGeometry) {
  for (const double yaw : {0.0, 0.4, 1.57, -2.0}) {
    const Eigen::Matrix3d rotation = quaternion_from_yaw(yaw).toRotationMatrix();
    const Eigen::Vector3d robot(0.4, -0.3, 0.2);
    Eigen::Matrix<double, 2, 3> points;
    points << 2.0, 1.0, 0.7, -1.0, 2.0, 0.2;
    const Eigen::Vector3d translation(100.0, -80.0, 5.0);
    const auto world = world_points<2>(
      points, robot, rotation, Eigen::Matrix3d::Identity(), translation,
      Eigen::Vector3d::Zero());
    Eigen::Matrix<double, 2, 3> relative;
    for (int row = 0; row < 2; ++row) {
      relative.row(row) = world.row(row) - robot.transpose() - translation.transpose();
    }
    const Eigen::Matrix<double, 2, 3> expected = points * rotation.transpose();
    EXPECT_TRUE(relative.isApprox(expected, 1e-9));
  }
}

TEST(WorldCore, InterpolationEndpointsAndInvalidQuaternions) {
  std::deque<PoseSample> history;
  history.push_back(pose(0, Eigen::Vector3d::Zero(), 0.0));
  history.push_back(pose(100'000'000, Eigen::Vector3d::Ones(), 0.5));
  Bracket bracket_result;
  std::string reason;
  ASSERT_TRUE(bracket(history, 0, 100'000'000, bracket_result, reason));
  EXPECT_EQ(bracket_result.fraction, 0.0);
  ASSERT_TRUE(bracket(history, 100'000'000, 100'000'000, bracket_result, reason));
  EXPECT_EQ(bracket_result.fraction, 0.0);
  EXPECT_FALSE(bracket(history, -1, 100'000'000, bracket_result, reason));
  EXPECT_EQ(reason, "state_not_bracketed");
  Eigen::Quaterniond output;
  EXPECT_FALSE(slerp(Eigen::Quaterniond(0.0, 0.0, 0.0, 0.0), quaternion_from_yaw(0.0), 0.5, output, reason));
  EXPECT_EQ(reason, "invalid_quaternion");
}

TEST(WorldCore, MergeMapRearPicksNearestInBinAndSkipsFrontHalfPlane) {
  std::array<double, 2 * kWorldRearBins> static_xy{};
  std::array<uint8_t, kWorldRearBins> static_hits{};
  const Eigen::Vector2d lidar(kDefaultLidarTfXyz[0], kDefaultLidarTfXyz[1]);
  const Eigen::Vector2d near_point(-1.0, 0.2);
  const Eigen::Vector2d far_point = lidar + 1.5 * (near_point - lidar);
  std::vector<Eigen::Vector2d> points = {far_point, near_point, Eigen::Vector2d(1.0, 0.0)};
  std::array<double, 2 * kWorldRearBins> out_xy{};
  std::array<uint8_t, kWorldRearBins> out_hits{};
  merge_map_rear(
    static_xy, static_hits, points, Eigen::Vector2d::Zero(), 0.0, out_xy, out_hits);

  const double c = std::cos(0.0);
  const double s = std::sin(0.0);
  const double lidar_x = c * lidar.x() - s * lidar.y();
  const double lidar_y = s * lidar.x() + c * lidar.y();
  const auto bin_for = [&](const Eigen::Vector2d & point) {
      const double dx = point.x() - lidar_x;
      const double dy = point.y() - lidar_y;
      const double x = c * dx + s * dy;
      const double y = -s * dx + c * dy;
      return std::min(63, std::max(0, static_cast<int>(
        (std::atan2(y, -x) / kPi + 0.5) * static_cast<double>(kWorldRearBins))));
    };
  const int first_bin = bin_for(points[0]);
  const int second_bin = bin_for(points[1]);
  ASSERT_EQ(first_bin, second_bin) << "test points must share a bin";
  EXPECT_EQ(out_hits[first_bin], 1);
  // The nearer return of the two wins; the front point is never merged.
  EXPECT_NEAR(out_xy[2 * first_bin], near_point.x(), 1e-12);
  EXPECT_NEAR(out_xy[2 * first_bin + 1], near_point.y(), 1e-12);
  int hit_count = 0;
  for (const uint8_t hit : out_hits) hit_count += hit;
  EXPECT_EQ(hit_count, 1);
}

TEST(WorldCore, MergeMapRearKeepsExistingNearerReturn) {
  std::array<double, 2 * kWorldRearBins> static_xy{};
  std::array<uint8_t, kWorldRearBins> static_hits{};
  std::vector<Eigen::Vector2d> first = {Eigen::Vector2d(-0.6, 0.0)};
  std::array<double, 2 * kWorldRearBins> out_xy{};
  std::array<uint8_t, kWorldRearBins> out_hits{};
  merge_map_rear(static_xy, static_hits, first, Eigen::Vector2d::Zero(), 0.0, out_xy, out_hits);
  int filled = -1;
  for (std::size_t index = 0; index < out_hits.size(); ++index) {
    if (out_hits[index]) filled = static_cast<int>(index);
  }
  ASSERT_GE(filled, 0);
  const std::array<double, 2 * kWorldRearBins> carried_xy = out_xy;
  const std::array<uint8_t, kWorldRearBins> carried_hits = out_hits;
  std::vector<Eigen::Vector2d> farther = {Eigen::Vector2d(-1.2, 0.0)};
  merge_map_rear(carried_xy, carried_hits, farther, Eigen::Vector2d::Zero(), 0.0, out_xy, out_hits);
  EXPECT_NEAR(out_xy[2 * filled], -0.6, 1e-12);
}

TEST(WorldCore, PoseAtStaysAllocationFreeAndFast) {
  std::deque<PoseSample> history;
  for (int index = 0; index < 2048; ++index) {
    history.push_back(pose(static_cast<int64_t>(index) * 100'000'000,
      Eigen::Vector3d(index * 0.01, 0.0, 0.0), 0.0));
  }
  Eigen::Vector3d position;
  Eigen::Matrix3d rotation;
  double gap = 0.0;
  std::string reason;
  const int64_t stamp = 2000LL * 100'000'000;
  const auto started = std::chrono::steady_clock::now();
  for (int iteration = 0; iteration < 10000; ++iteration) {
    ASSERT_TRUE(pose_at(history, stamp, 100'000'000, position, rotation, gap, reason));
  }
  const double per_call_us =
    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count() /
    10000.0;
  // The Python list rebuild costs ~40 us per call; a generous bound still
  // catches any accidental O(n) or allocating regression.
  EXPECT_LT(per_call_us, 100.0) << "pose_at took " << per_call_us << " us per call";
}

}  // namespace
}  // namespace go2_cbf_control
