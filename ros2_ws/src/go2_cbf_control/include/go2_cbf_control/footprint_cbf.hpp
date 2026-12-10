#pragma once

#include <array>
#include <cmath>

namespace go2_cbf_control {

// All positions and velocities are expressed in the current body frame.
// Obstacle velocity is an inertial velocity expressed in that frame.
struct FootprintPoint {
  double x, y, radius;
};

struct FootprintBarrier {
  std::array<double, 3> a;
  double b;
};

inline FootprintBarrier footprint_barrier(
  const FootprintPoint & point, const std::array<double, 2> & obstacle,
  const std::array<double, 2> & obstacle_velocity,
  const std::array<double, 2> & velocity, double omega,
  double margin, double gamma1, double gamma2)
{
  const double rx = point.x - obstacle[0];
  const double ry = point.y - obstacle[1];
  const double wx = velocity[0] - omega * point.y - obstacle_velocity[0];
  const double wy = velocity[1] + omega * point.x - obstacle_velocity[1];
  const double cx = -omega * velocity[1] - omega * omega * point.x;
  const double cy = omega * velocity[0] - omega * omega * point.y;
  const double distance = point.radius + margin;
  return {{2.0 * rx, 2.0 * ry, 2.0 * (ry * point.x - rx * point.y)},
    2.0 * (rx * cx + ry * cy + wx * wx + wy * wy) +
    2.0 * (gamma1 + gamma2) * (rx * wx + ry * wy) +
    gamma1 * gamma2 * (rx * rx + ry * ry - distance * distance)};
}

// The selected obstacle list is in world-aligned axes, relative to the robot.
// Rotate once per obstacle and reuse the result for all footprint points.
template<typename PointArray, typename FootprintArray, typename BarrierArray>
int build_footprint_barriers(
  const PointArray & obstacles, int count, const FootprintArray & footprint,
  double yaw, const std::array<double, 2> & velocity, double yaw_rate,
  double margin, double gamma1, double gamma2, BarrierArray & barriers)
{
  const double c = std::cos(yaw), s = std::sin(yaw);
  struct Kinematics { double vx, vy, ax, ay; };
  std::array<Kinematics, 8> kinematics{};
  for (std::size_t i = 0; i < footprint.size(); ++i) {
    const auto & point = footprint[i];
    kinematics[i] = {velocity[0] - yaw_rate * point.y, velocity[1] + yaw_rate * point.x,
      -yaw_rate * velocity[1] - yaw_rate * yaw_rate * point.x,
      yaw_rate * velocity[0] - yaw_rate * yaw_rate * point.y};
  }
  int out = 0;
  for (int i = 0; i < count; ++i) {
    const auto & p = obstacles[i];
    const std::array<double, 2> position{c*p.x + s*p.y, -s*p.x + c*p.y};
    const std::array<double, 2> obstacle_velocity{
      c*p.velocity_x + s*p.velocity_y, -s*p.velocity_x + c*p.velocity_y};
    for (std::size_t j = 0; j < footprint.size(); ++j) {
      const auto & point = footprint[j];
      const auto & k = kinematics[j];
      const double rx = point.x - position[0], ry = point.y - position[1];
      const double wx = k.vx - obstacle_velocity[0], wy = k.vy - obstacle_velocity[1];
      const double radius = point.radius + margin + p.margin_adjustment;
      barriers[out++] = {{2*rx, 2*ry, 2*(ry*point.x - rx*point.y)},
        2*(rx*k.ax + ry*k.ay + wx*wx + wy*wy) +
        2*(gamma1 + gamma2)*(rx*wx + ry*wy) + gamma1*gamma2*(rx*rx + ry*ry - radius*radius)};
    }
  }
  return out;
}

inline double minimum_over_box(
  const FootprintBarrier & barrier, const std::array<double, 3> & lower,
  const std::array<double, 3> & upper)
{
  double minimum = barrier.b;
  for (std::size_t i = 0; i < 3; ++i) {
    minimum += barrier.a[i] * (barrier.a[i] >= 0.0 ? lower[i] : upper[i]);
  }
  return minimum;
}

}  // namespace go2_cbf_control
