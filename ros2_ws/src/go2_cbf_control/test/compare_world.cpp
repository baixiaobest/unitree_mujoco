// Stdin/stdout parity harness for go2_cbf_control/world_core.hpp.
// One command per line; values are whitespace separated. Prints one line per
// command so test/test_cbf_world_cpp_parity.py can diff against numpy.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "go2_cbf_control/world_core.hpp"

namespace {

using go2_cbf_control::AlignedState;
using go2_cbf_control::Bracket;
using go2_cbf_control::PoseSample;
using go2_cbf_control::VelocitySample;

void print(const Eigen::Matrix3d & value) {
  for (int row = 0; row < 3; ++row) {
    for (int column = 0; column < 3; ++column) {
      std::cout << value(row, column) << ' ';
    }
  }
}

void failure(const std::string & reason) { std::cout << "E " << reason << '\n'; }

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cout << std::setprecision(17);
  std::deque<PoseSample> poses;
  std::deque<VelocitySample> velocities;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream stream(line);
    char command = ' ';
    stream >> command;
    if (!stream || command == '#') continue;
    if (command == 'Q') break;
    if (command == 'C') {
      poses.clear();
      velocities.clear();
      std::cout << "OK\n";
      continue;
    }
    if (command == 'P') {
      PoseSample sample;
      double px = 0, py = 0, pz = 0, qx = 0, qy = 0, qz = 0, qw = 1;
      stream >> sample.stamp_ns >> px >> py >> pz >> qx >> qy >> qz >> qw;
      sample.position = Eigen::Vector3d(px, py, pz);
      sample.orientation = Eigen::Quaterniond(qw, qx, qy, qz);
      poses.push_back(sample);
      std::cout << "OK\n";
      continue;
    }
    if (command == 'V') {
      VelocitySample sample;
      double vx = 0, vy = 0, vz = 0;
      stream >> sample.stamp_ns >> vx >> vy >> vz;
      sample.velocity = Eigen::Vector3d(vx, vy, vz);
      velocities.push_back(sample);
      std::cout << "OK\n";
      continue;
    }
    if (command == 'X') {
      int64_t stamp = 0, max_gap = 0;
      stream >> stamp >> max_gap;
      Eigen::Vector3d position;
      Eigen::Matrix3d rotation;
      double gap = 0;
      std::string reason;
      if (!go2_cbf_control::pose_at(poses, stamp, max_gap, position, rotation, gap, reason)) {
        failure(reason);
        continue;
      }
      std::cout << "OK " << position.x() << ' ' << position.y() << ' ' << position.z() << ' ';
      print(rotation);
      std::cout << gap << '\n';
      continue;
    }
    if (command == 'A') {
      int64_t now = 0, max_age = 0, max_gap = 0;
      Eigen::Matrix3d world_rotation;
      Eigen::Vector3d translation, offset;
      stream >> now >> max_age >> max_gap;
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) stream >> world_rotation(row, column);
      }
      stream >> translation.x() >> translation.y() >> translation.z();
      stream >> offset.x() >> offset.y() >> offset.z();
      AlignedState state;
      std::string reason;
      if (!go2_cbf_control::aligned_state(
            poses, velocities, 0, velocities.size(), world_rotation, translation, offset,
            now, max_age, max_gap, state, reason)) {
        failure(reason);
        continue;
      }
      std::cout << "OK " << state.stamp_ns << ' ' << state.position.x() << ' '
                << state.position.y() << ' ' << state.position.z() << ' ' << state.yaw
                << ' ' << state.velocity.x() << ' ' << state.velocity.y() << ' '
                << state.velocity.z() << ' ' << state.gap_s << '\n';
      continue;
    }
    if (command == 'W') {
      int count = 0;
      stream >> count;
      Eigen::Vector3d position, translation, offset;
      Eigen::Matrix3d rotation, world_rotation;
      stream >> position.x() >> position.y() >> position.z();
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) stream >> rotation(row, column);
      }
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) stream >> world_rotation(row, column);
      }
      stream >> translation.x() >> translation.y() >> translation.z();
      stream >> offset.x() >> offset.y() >> offset.z();
      Eigen::Matrix<double, Eigen::Dynamic, 3> points(count, 3);
      for (int row = 0; row < count; ++row) {
        stream >> points(row, 0) >> points(row, 1) >> points(row, 2);
      }
      const auto result = go2_cbf_control::world_points<Eigen::Dynamic>(
        points, position, rotation, world_rotation, translation, offset);
      std::cout << "OK";
      for (int row = 0; row < count; ++row) {
        std::cout << ' ' << result(row, 0) << ' ' << result(row, 1) << ' ' << result(row, 2);
      }
      std::cout << '\n';
      continue;
    }
    if (command == 'M') {
      int count = 0;
      stream >> count;
      std::array<double, 2 * go2_cbf_control::kWorldRearBins> static_xy{};
      std::array<uint8_t, go2_cbf_control::kWorldRearBins> static_hits{};
      for (double & value : static_xy) stream >> value;
      for (auto & value : static_hits) {
        int hit = 0;
        stream >> hit;
        value = static_cast<uint8_t>(hit);
      }
      Eigen::Vector2d robot_xy;
      double yaw = 0;
      stream >> robot_xy.x() >> robot_xy.y() >> yaw;
      std::vector<Eigen::Vector2d> points;
      points.reserve(static_cast<std::size_t>(std::max(0, count)));
      for (int index = 0; index < count; ++index) {
        double x = 0, y = 0;
        stream >> x >> y;
        points.emplace_back(x, y);
      }
      std::array<double, 2 * go2_cbf_control::kWorldRearBins> out_xy{};
      std::array<uint8_t, go2_cbf_control::kWorldRearBins> out_hits{};
      go2_cbf_control::merge_map_rear(
        static_xy, static_hits, points, robot_xy, yaw, out_xy, out_hits);
      std::cout << "OK";
      for (const double value : out_xy) std::cout << ' ' << value;
      for (const uint8_t value : out_hits) std::cout << ' ' << static_cast<int>(value);
      std::cout << '\n';
      continue;
    }
    failure("unknown_command");
  }
  return 0;
}
