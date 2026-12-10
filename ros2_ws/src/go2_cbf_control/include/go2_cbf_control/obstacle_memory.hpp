#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace go2_cbf_control {

struct MemoryPoint {
  double x, y, z, observed_at;
  std::int64_t cell_x, cell_y;
  bool seen_occupied{};
};

// The caller supplies points in a continuous frame and monotonic timestamps.
// Cells persist until timeout, radius removal, or capacity eviction.
class ObstacleMemory {
 public:
  explicit ObstacleMemory(double resolution = 0.1, double radius = 2.0,
                          double timeout = 3.0, std::size_t capacity = 100)
  : resolution_(resolution), radius_(radius), timeout_(timeout), capacity_(capacity) {
    if (!std::isfinite(resolution) || !std::isfinite(radius) || !std::isfinite(timeout) ||
        resolution <= 0 || radius <= 0 || timeout <= 0 || capacity == 0) {
      throw std::invalid_argument("Invalid obstacle memory configuration");
    }
    points_.reserve(capacity);
  }

  void clear() { points_.clear(); }

  void begin_scan() {
    for (auto & p : points_) p.seen_occupied = false;
  }

  void prune(double now, double robot_x, double robot_y) {
    points_.erase(std::remove_if(points_.begin(), points_.end(), [&](const MemoryPoint & p) {
      if (now < p.observed_at || now - p.observed_at > timeout_) { ++expired_; return true; }
      if (std::hypot(p.x - robot_x, p.y - robot_y) > radius_) { ++out_of_range_; return true; }
      return false;
    }), points_.end());
  }

  // Remove representative points inside the measured body footprint.
  void clear_footprint(double x, double y, double yaw, double half_length, double half_width) {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(yaw)) return;
    const double c = std::cos(yaw), s = std::sin(yaw);
    const auto before = points_.size();
    points_.erase(std::remove_if(points_.begin(), points_.end(), [&](const MemoryPoint & p) {
      const double dx = p.x - x, dy = p.y - y;
      return std::abs(c * dx + s * dy) < half_length &&
             std::abs(-s * dx + c * dy) < half_width;
    }), points_.end());
    cleared_ += before - points_.size();
  }

  void observe(double x, double y, double z, double now, double robot_x, double robot_y) {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || !std::isfinite(now) ||
        !std::isfinite(robot_x) || !std::isfinite(robot_y) ||
        std::hypot(x - robot_x, y - robot_y) > radius_) return;
    const double cx = std::floor(x / resolution_), cy = std::floor(y / resolution_);
    // Bound conversion before casting and avoid extreme coordinates overflowing int64.
    constexpr double limit = 9.0e18;
    if (std::abs(cx) >= limit || std::abs(cy) >= limit) return;
    const auto ix = static_cast<std::int64_t>(cx), iy = static_cast<std::int64_t>(cy);
    for (auto & p : points_) {
      if (p.cell_x == ix && p.cell_y == iy) {
        // Preserve an actual return nearest the robot among observations in
        // this scan; do not shift the obstacle to the cell center.
        if (!p.seen_occupied || std::hypot(x - robot_x, y - robot_y) <
                                std::hypot(p.x - robot_x, p.y - robot_y)) {
          p.x = x; p.y = y; p.z = z;
        }
        p.observed_at = now; p.seen_occupied = true;
        return;
      }
    }
    if (points_.size() >= capacity_) {
      ++cap_hits_;
      // Protect the nearest point in each angular sector. Evict the farthest
      // unprotected point only if the new observation is closer, or supplies
      // a previously unrepresented direction.
      constexpr double pi = 3.14159265358979323846;
      auto sector = [&](double px, double py) {
        return std::clamp(static_cast<int>((std::atan2(py - robot_y, px - robot_x) + pi) * 16 / (2 * pi)), 0, 15);
      };
      std::array<std::size_t, 16> nearest;
      nearest.fill(points_.size());
      for (std::size_t i = 0; i < points_.size(); ++i) {
        const int bin = sector(points_[i].x, points_[i].y);
        if (nearest[bin] == points_.size() ||
            std::hypot(points_[i].x - robot_x, points_[i].y - robot_y) <
            std::hypot(points_[nearest[bin]].x - robot_x, points_[nearest[bin]].y - robot_y)) nearest[bin] = i;
      }
      std::size_t victim = points_.size();
      double farthest = -1;
      for (std::size_t i = 0; i < points_.size(); ++i) {
        if (std::find(nearest.begin(), nearest.end(), i) != nearest.end()) continue;
        const double distance = std::hypot(points_[i].x - robot_x, points_[i].y - robot_y);
        if (distance > farthest) { farthest = distance; victim = i; }
      }
      if (victim == points_.size()) {
        // For capacities below the sector count there may be no unprotected
        // point. Only replace a representative in the same sector if nearer.
        victim = nearest[sector(x, y)];
        if (victim == points_.size()) return;
        farthest = std::hypot(points_[victim].x - robot_x, points_[victim].y - robot_y);
      }
      if (nearest[sector(x, y)] != points_.size() && std::hypot(x - robot_x, y - robot_y) >= farthest) return;
      points_[victim] = {x, y, z, now, ix, iy, true};
      ++evictions_;
      return;
    }
    points_.push_back({x, y, z, now, ix, iy, true});
  }

  std::vector<std::size_t> select_rear(double x, double y, double yaw,
                                       std::size_t limit = 16) const {
    constexpr double pi = 3.14159265358979323846;
    struct Candidate { std::size_t index; double distance; int sector; };
    std::vector<Candidate> candidates;
    const double c = std::cos(yaw), s = std::sin(yaw);
    for (std::size_t i = 0; i < points_.size(); ++i) {
      const double dx = points_[i].x - x, dy = points_[i].y - y;
      const double bx = c * dx + s * dy, by = -s * dx + c * dy;
      if (bx >= 0) continue;
      const double angle = std::atan2(by, -bx);
      const int sector = std::clamp(static_cast<int>((angle / pi + 0.5) * 16), 0, 15);
      candidates.push_back({i, std::hypot(dx, dy), sector});
    }
    std::sort(candidates.begin(), candidates.end(), [](const auto & a, const auto & b) {
      return a.distance == b.distance ? a.index < b.index : a.distance < b.distance;
    });
    std::array<bool, 16> sectors{};
    std::vector<std::size_t> selected;
    for (const auto & p : candidates) {
      if (selected.size() == limit) break;
      if (!sectors[p.sector]) { sectors[p.sector] = true; selected.push_back(p.index); }
    }
    for (const auto & p : candidates) {
      if (selected.size() == limit) break;
      if (std::find(selected.begin(), selected.end(), p.index) == selected.end()) selected.push_back(p.index);
    }
    return selected;
  }

  const std::vector<MemoryPoint> & points() const { return points_; }
  std::uint64_t cap_hits() const { return cap_hits_; }
  std::uint64_t evictions() const { return evictions_; }
  std::uint64_t cleared() const { return cleared_; }
  std::uint64_t expired() const { return expired_; }
  std::uint64_t out_of_range() const { return out_of_range_; }

 private:
  double resolution_, radius_, timeout_;
  std::size_t capacity_;
  std::vector<MemoryPoint> points_;
  std::uint64_t cap_hits_{};
  std::uint64_t evictions_{};
  std::uint64_t cleared_{}, expired_{}, out_of_range_{};
};

}  // namespace go2_cbf_control
