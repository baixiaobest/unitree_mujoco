#pragma once
// ROS-independent port of go2_dds_ros2_bridge/cbf_world.py.
// Geometry, quaternion interpolation and bounded measured-state alignment for
// the world-frame CBF. Keep this translation unit free of ROS headers so the
// parity tests can compile it with plain g++.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include <Eigen/Dense>

namespace go2_cbf_control {

// Mirrors go2_dds_ros2_bridge.tf_utils.DEFAULT_LIDAR_TF_XYZ.
inline constexpr std::array<double, 3> kDefaultLidarTfXyz = {0.3183, 0.00482, -0.1};
inline constexpr std::size_t kWorldFrontBins = 128;
inline constexpr std::size_t kWorldRearBins = 64;
inline constexpr double kPi = 3.14159265358979323846;

struct PoseSample {
  int64_t stamp_ns{};
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  Eigen::Quaterniond orientation{Eigen::Quaterniond::Identity()};
};

struct VelocitySample {
  int64_t stamp_ns{};
  Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
};

struct Bracket {
  std::size_t left{};
  std::size_t right{};
  double fraction{};
};

struct AlignedState {
  int64_t stamp_ns{};
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  double yaw{};
  Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
  double gap_s{};
};

// Same expression as tf_utils.rotation_matrix_from_quaternion_xyzw so the
// parity test can compare against numpy without a reordering difference.
inline Eigen::Matrix3d rotation_matrix_from_quaternion_xyzw(
  const double qx, const double qy, const double qz, const double qw) {
  const double xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const double xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const double wx = qw * qx, wy = qw * qy, wz = qw * qz;
  Eigen::Matrix3d rotation;
  rotation <<
    1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy),
    2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
    2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy);
  return rotation;
}

// Bounded interpolation bracket over [begin, end). An exact sample does not
// interpolate across a gap; a stamp outside the range is never extrapolated.
// Indices are absolute deque positions so callers can index the sample back.
template <typename Sample>
bool bracket_range(
  const std::deque<Sample> & history, const std::size_t begin, const std::size_t end,
  const int64_t stamp_ns, const int64_t max_gap_ns, Bracket & out, std::string & reason) {
  if (end <= begin || end > history.size()) {
    reason = "state_not_bracketed";
    return false;
  }
  const auto first = history.begin() + static_cast<std::ptrdiff_t>(begin);
  const auto last = history.begin() + static_cast<std::ptrdiff_t>(end);
  const auto iterator = std::lower_bound(
    first, last, stamp_ns,
    [](const Sample & sample, const int64_t value) { return sample.stamp_ns < value; });
  const std::size_t index = static_cast<std::size_t>(iterator - history.begin());
  if (iterator != last && iterator->stamp_ns == stamp_ns) {
    out = {index, index, 0.0};
    return true;
  }
  if (iterator == first || iterator == last) {
    reason = "state_not_bracketed";
    return false;
  }
  const Sample & left = history[index - 1];
  const Sample & right = history[index];
  if (right.stamp_ns - left.stamp_ns > max_gap_ns) {
    reason = "state_interpolation_gap";
    return false;
  }
  out = {index - 1, index,
    static_cast<double>(stamp_ns - left.stamp_ns) / static_cast<double>(right.stamp_ns - left.stamp_ns)};
  return true;
}

template <typename Sample>
bool bracket(
  const std::deque<Sample> & history, const int64_t stamp_ns,
  const int64_t max_gap_ns, Bracket & out, std::string & reason) {
  return bracket_range(history, 0, history.size(), stamp_ns, max_gap_ns, out, reason);
}

inline bool slerp(
  const Eigen::Quaterniond & a_input, const Eigen::Quaterniond & b_input,
  const double fraction, Eigen::Quaterniond & out, std::string & reason) {
  Eigen::Vector4d a = a_input.coeffs();
  Eigen::Vector4d b = b_input.coeffs();
  if (!a.allFinite() || !b.allFinite() || std::min(a.norm(), b.norm()) < 1e-9) {
    reason = "invalid_quaternion";
    return false;
  }
  a /= a.norm();
  b /= b.norm();
  double dot = a.dot(b);
  if (dot < 0.0) {
    b = -b;
    dot = -dot;
  }
  Eigen::Vector4d value;
  if (dot > 0.9995) {
    value = a + fraction * (b - a);
    value /= value.norm();
  } else {
    const double angle = std::acos(std::clamp(dot, -1.0, 1.0));
    value = (std::sin((1.0 - fraction) * angle) * a + std::sin(fraction * angle) * b) / std::sin(angle);
  }
  out = Eigen::Quaterniond(value[3], value[0], value[1], value[2]);
  return true;
}

inline bool pose_at(
  const std::deque<PoseSample> & history, const int64_t stamp_ns,
  const int64_t max_gap_ns, Eigen::Vector3d & position, Eigen::Matrix3d & rotation,
  double & gap_s, std::string & reason) {
  Bracket bracket_result;
  if (!bracket(history, stamp_ns, max_gap_ns, bracket_result, reason)) return false;
  const PoseSample & left = history[bracket_result.left];
  const PoseSample & right = history[bracket_result.right];
  position = (1.0 - bracket_result.fraction) * left.position + bracket_result.fraction * right.position;
  Eigen::Quaterniond orientation;
  if (!slerp(left.orientation, right.orientation, bracket_result.fraction, orientation, reason)) return false;
  rotation = rotation_matrix_from_quaternion_xyzw(
    orientation.x(), orientation.y(), orientation.z(), orientation.w());
  gap_s = static_cast<double>(right.stamp_ns - left.stamp_ns) * 1e-9;
  return true;
}

// Newest state that pose history can bracket, with velocity rotated at its own
// attitude and the body/base lever arm applied once. `velocity_begin`/`end`
// restrict velocities to samples covered by pose history without copying.
inline bool aligned_state(
  const std::deque<PoseSample> & poses, const std::deque<VelocitySample> & velocities,
  const std::size_t velocity_begin, const std::size_t velocity_end,
  const Eigen::Matrix3d & world_rotation, const Eigen::Vector3d & world_translation,
  const Eigen::Vector3d & body_base_offset, const int64_t now_ns,
  const int64_t max_age_ns, const int64_t max_gap_ns,
  AlignedState & out, std::string & reason) {
  if (poses.empty() || velocity_end <= velocity_begin) {
    reason = "state_unavailable";
    return false;
  }
  const int64_t stamp_ns = std::min(
    {poses.back().stamp_ns, velocities[velocity_end - 1].stamp_ns, now_ns});
  if (now_ns - stamp_ns > max_age_ns) {
    reason = "state_stale";
    return false;
  }
  Eigen::Vector3d position;
  Eigen::Matrix3d rotation;
  double gap_s = 0.0;
  if (!pose_at(poses, stamp_ns, max_gap_ns, position, rotation, gap_s, reason)) return false;
  Bracket velocity_bracket;
  if (!bracket_range(velocities, velocity_begin, velocity_end, stamp_ns, max_gap_ns, velocity_bracket, reason)) {
    return false;
  }
  std::array<Eigen::Vector3d, 2> world_velocities;
  const std::size_t samples[2] = {velocity_bracket.left, velocity_bracket.right};
  for (std::size_t index = 0; index < 2; ++index) {
    const VelocitySample & sample = velocities[samples[index]];
    Eigen::Vector3d sample_position;
    Eigen::Matrix3d sample_rotation;
    double sample_gap_s = 0.0;
    if (!pose_at(poses, sample.stamp_ns, max_gap_ns, sample_position, sample_rotation, sample_gap_s, reason)) {
      return false;
    }
    gap_s = std::max(gap_s, sample_gap_s);
    world_velocities[index] = world_rotation * sample_rotation * sample.velocity;
  }
  const Eigen::Vector3d velocity =
    (1.0 - velocity_bracket.fraction) * world_velocities[0] + velocity_bracket.fraction * world_velocities[1];
  rotation = world_rotation * rotation;
  out.stamp_ns = stamp_ns;
  out.position = world_rotation * position + world_translation + rotation * body_base_offset;
  out.yaw = std::atan2(rotation(1, 0), rotation(0, 0));
  out.velocity = velocity;
  out.gap_s = std::max(gap_s,
    static_cast<double>(velocities[velocity_bracket.right].stamp_ns -
      velocities[velocity_bracket.left].stamp_ns) * 1e-9);
  return true;
}

// Full XYZ base->body->camera_init->world. `position` is the body origin, as in
// the Python caller; the base_link offset is rotated by the body attitude.
// Accepts any matrix expression (including Eigen::Map over message arrays).
template <int Rows, typename Derived>
Eigen::Matrix<double, Rows, 3> world_points(
  const Eigen::MatrixBase<Derived> & points, const Eigen::Vector3d & position,
  const Eigen::Matrix3d & rotation, const Eigen::Matrix3d & world_rotation,
  const Eigen::Vector3d & world_translation, const Eigen::Vector3d & body_base_offset) {
  const Eigen::Matrix3d transform = world_rotation * rotation;
  const Eigen::Vector3d shift = world_rotation * position + world_translation;
  const Eigen::RowVector3d offset = body_base_offset.transpose();
  const Eigen::RowVector3d translation = shift.transpose();
  Eigen::Matrix<double, Rows, 3> out = (points.rowwise() + offset) * transform.transpose();
  out.rowwise() += translation;
  return out;
}

// Merge mapped rear points into the 64 static bins, nearest return per bin.
// Only the rear bins are touched, matching the Python merge. The caller decides
// freshness and whether mapping is enabled at all.
inline void merge_map_rear(
  const std::array<double, 2 * kWorldRearBins> & static_xy,
  const std::array<uint8_t, kWorldRearBins> & static_hits,
  const std::vector<Eigen::Vector2d> & map_points, const Eigen::Vector2d & robot_xy,
  const double yaw, std::array<double, 2 * kWorldRearBins> & out_static_xy,
  std::array<uint8_t, kWorldRearBins> & out_static_hits) {
  std::array<double, 2 * kWorldRearBins> merged_xy = static_xy;
  std::array<uint8_t, kWorldRearBins> merged_hits = static_hits;
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  const double lidar_x = robot_xy.x() + c * kDefaultLidarTfXyz[0] - s * kDefaultLidarTfXyz[1];
  const double lidar_y = robot_xy.y() + s * kDefaultLidarTfXyz[0] + c * kDefaultLidarTfXyz[1];
  for (const Eigen::Vector2d & point : map_points) {
    const double dx = point.x() - lidar_x;
    const double dy = point.y() - lidar_y;
    const double x = c * dx + s * dy;
    const double y = -s * dx + c * dy;
    if (x >= 0.0) continue;
    const int index = std::min(static_cast<int>(kWorldRearBins) - 1, std::max(0,
      static_cast<int>((std::atan2(y, -x) / kPi + 0.5) * static_cast<double>(kWorldRearBins))));
    const double old_x = merged_xy[2 * index];
    const double old_y = merged_xy[2 * index + 1];
    if (!merged_hits[index] ||
      dx * dx + dy * dy < (old_x - lidar_x) * (old_x - lidar_x) + (old_y - lidar_y) * (old_y - lidar_y)) {
      merged_xy[2 * index] = point.x();
      merged_xy[2 * index + 1] = point.y();
      merged_hits[index] = 1;
    }
  }
  out_static_xy = merged_xy;
  out_static_hits = merged_hits;
}

}  // namespace go2_cbf_control
