// Stdin/stdout parity harness for go2_cbf_control/map_core.hpp.
// One command per line; values are whitespace separated. Prints one line per
// command so test/test_cbf_map_cpp_parity.py can diff against numpy.
//
// Commands:
//   L <pcd path>                       load a PCD, print the finite point count
//   V <size>                           voxel downsample, print count + sample
//   P <x> <y> <z>                      append one point to the current set
//   C                                  clear the current point set
//   F <lx> <ly> <max_range> <min_sup>  run floor_and_rear, print the result
//   Q                                  exit
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "go2_cbf_control/map_core.hpp"

namespace {

using go2_cbf_control::FloorParams;
using go2_cbf_control::FloorResult;

void failure(const std::string & reason) { std::cout << "E " << reason << '\n'; }

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cout << std::setprecision(17);
  std::vector<Eigen::Vector3d> points;
  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream stream(line);
    char command = ' ';
    stream >> command;
    if (!stream || command == '#') continue;
    if (command == 'Q') break;
    if (command == 'C') {
      points.clear();
      std::cout << "OK\n";
      continue;
    }
    if (command == 'L') {
      std::string path;
      stream >> path;
      try {
        points = go2_cbf_control::load_pcd_xyz(path);
        std::cout << "OK " << points.size() << '\n';
      } catch (const std::exception & error) {
        failure(error.what());
      }
      continue;
    }
    if (command == 'V') {
      double size = 0.0;
      stream >> size;
      try {
        points = go2_cbf_control::voxel_downsample(points, size);
        std::cout << "OK " << points.size();
        for (std::size_t index = 0; index < std::min<std::size_t>(3, points.size()); ++index) {
          std::cout << ' ' << points[index].x() << ' ' << points[index].y() << ' '
                    << points[index].z();
        }
        std::cout << '\n';
      } catch (const std::exception & error) {
        failure(error.what());
      }
      continue;
    }
    if (command == 'P') {
      double x = 0, y = 0, z = 0;
      stream >> x >> y >> z;
      points.emplace_back(x, y, z);
      std::cout << "OK\n";
      continue;
    }
    if (command == 'F') {
      double lx = 0, ly = 0, max_range = 8.0;
      int min_support = 3;
      stream >> lx >> ly >> max_range >> min_support;
      FloorParams params;
      params.max_range = max_range;
      params.min_support_points = static_cast<std::size_t>(std::max(1, min_support));
      params.lidar_origin_xy = Eigen::Vector2d(lx, ly);
      const std::optional<FloorResult> result =
        go2_cbf_control::floor_and_rear_base(points, params);
      if (!result.has_value()) {
        std::cout << "N\n";
        continue;
      }
      std::cout << "OK " << result->plane.x() << ' ' << result->plane.y() << ' '
                << result->plane.z() << ' ' << result->support.size() << ' '
                << result->rear.size() << ' ' << result->filtered.size() << ' '
                << result->rejected.size() << '\n';
      for (const Eigen::Vector3d & point : result->rear) {
        std::cout << "R " << point.x() << ' ' << point.y() << ' ' << point.z() << '\n';
      }
      std::cout << "END\n";
      continue;
    }
    failure("unknown_command");
  }
  return 0;
}
