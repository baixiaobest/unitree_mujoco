#pragma once
// Geometry helpers shared by the native CBF nodes. Kept in their own header so
// the ROS-free cores can be compiled standalone by the parity harnesses.
#include <array>

#include <Eigen/Dense>

namespace go2_cbf_control {

// Mirrors go2_dds_ros2_bridge.tf_utils.DEFAULT_LIDAR_TF_XYZ.
inline constexpr std::array<double, 3> kDefaultLidarTfXyz = {0.3183, 0.00482, -0.1};
inline constexpr double kPi = 3.14159265358979323846;

// Same expression as tf_utils.rotation_matrix_from_quaternion_xyzw so the
// parity tests can compare against numpy without a reordering difference.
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

}  // namespace go2_cbf_control
