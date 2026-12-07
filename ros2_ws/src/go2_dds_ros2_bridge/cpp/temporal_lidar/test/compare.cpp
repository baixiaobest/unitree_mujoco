#include "core.hpp"
#include <iomanip>
#include <iostream>
using namespace temporal;
void point(const Vec &p) {
  std::cout << p.x() << ' ' << p.y() << ' ' << p.z() << ' ';
}
Pose read_pose() {
  Pose p;
  std::cin >> p.p.x() >> p.p.y() >> p.p.z() >> p.q.w() >> p.q.x() >> p.q.y() >>
      p.q.z();
  return p;
}
int main() {
  std::cout << std::setprecision(17);
  char mode;
  while (std::cin >> mode) {
    size_t n;
    std::cin >> n;
    if (mode == 'D') {
      Pose a = read_pose(), b = read_pose(), ref = read_pose();
      Cloud c;
      c.min_time = 1e99;
      c.max_time = -1e99;
      for (size_t i = 0; i < n; ++i) {
        Vec p;
        double t;
        std::cin >> p.x() >> p.y() >> p.z() >> t;
        c.points.push_back(p);
        c.offsets.push_back(t);
        c.min_time = std::min(c.min_time, t);
        c.max_time = std::max(c.max_time, t);
      }
      Points out;
      deskew(c, a, b, ref, out);
      for (auto &p : out)
        point(p);
      std::cout << '\n';
    } else if (mode == 'R') {
      Config c;
      std::cin >> c.fov >> c.min_hits >> c.min_coverage >> c.percentile >>
          c.world_bins;
      Pose ref = read_pose();
      Vec current;
      double yaw;
      std::cin >> current.x() >> current.y() >> current.z() >> yaw;
      Points points;
      for (size_t i = 0; i < n; ++i) {
        Vec p;
        std::cin >> p.x() >> p.y() >> p.z();
        points.push_back(p);
      }
      Reducer reducer;
      auto s = reducer.reduce(points, ref, c, 0, 1);
      auto bins = cbf(s, c);
      auto projection = project({s}, current, c);
      for (auto &p : s.base)
        point(p);
      for (auto state : s.states)
        std::cout << int(state) << ' ';
      std::cout << '\n';
      for (auto &p : bins.front)
        point(p);
      for (auto x : bins.hits)
        std::cout << int(x) << ' ';
      std::cout << '\n';
      for (auto &p : bins.rear_xy)
        std::cout << p.x() << ' ' << p.y() << ' ';
      for (auto x : bins.rear_hits)
        std::cout << int(x) << ' ';
      std::cout << '\n';
      for (auto &p : bins.rear)
        point(p);
      for (auto x : bins.rear_xyz_hits)
        std::cout << int(x) << ' ';
      std::cout << '\n';
      for (int frame = 0; frame < 4; ++frame)
        for (int col = 0; col < 128; ++col)
          std::cout << projection.distances[frame * 256 + front_index(yaw, col)]
                    << ' ';
      for (int frame = 0; frame < 4; ++frame)
        for (int col = 0; col < 128; ++col)
          std::cout
              << int(projection.validity[frame * 256 + front_index(yaw, col)])
              << ' ';
      std::cout << '\n';
    }
  }
}
