#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace temporal {
constexpr double pi = 3.14159265358979323846;
using Vec = Eigen::Vector3d;
using Quat = Eigen::Quaterniond;
using Points = std::vector<Vec>;
struct Pose {
  Vec p = Vec::Zero();
  Quat q = Quat::Identity();
  Vec apply(const Vec &v) const { return q * v + p; }
};
struct Config {
  double period = .065, tolerance = .025, min_z = -.25, static_min_z = -.25,
         max_z = 1.4;
  double max_range = 20, fov = 180, percentile = .1, coverage_min = 2;
  int rays = 256, min_hits = 1, min_coverage = 1, world_bins = 256;
  void validate() const {
    if (!(period > 0 && tolerance >= 0 && max_range > 0 && fov > 0 &&
          fov < 360 && percentile >= 0 && percentile <= 1 &&
          coverage_min >= 0 && coverage_min <= max_range && min_z <= max_z &&
          static_min_z <= max_z) ||
        rays <= 0 || rays % 128 || min_hits <= 0 || min_coverage <= 0 ||
        world_bins <= 0 || world_bins > 256 || 256 % world_bins)
      throw std::invalid_argument(
          "Invalid temporal lidar geometry configuration");
  }
};
inline bool adjacent(int64_t a, int64_t b, const Config &c) {
  double dt = (static_cast<long double>(b) - a) / 1e9L;
  return dt > 0 && std::abs(dt - c.period) <= c.tolerance;
}
inline int64_t point_stamp(int64_t header, double seconds) {
  long double ns = std::nearbyint(static_cast<long double>(seconds * 1e9));
  if (!std::isfinite(seconds) || ns < 0 ||
      ns > std::numeric_limits<int64_t>::max() ||
      ns > static_cast<long double>(std::numeric_limits<int64_t>::max()) -
               header)
    throw std::invalid_argument("Point time out of nanosecond range");
  return header + static_cast<int64_t>(ns);
}
// NumPy's default quantile: linear interpolation between adjacent order
// statistics.
inline double quantile(std::vector<double> &v, double probability) {
  if (v.empty())
    throw std::invalid_argument("Empty quantile");
  double pos = (v.size() - 1) * probability;
  size_t lo = static_cast<size_t>(pos),
         hi = static_cast<size_t>(std::ceil(pos));
  std::nth_element(v.begin(), v.begin() + lo, v.end());
  double a = v[lo];
  if (lo == hi)
    return a;
  double b = *std::min_element(v.begin() + hi, v.end());
  double t = pos - lo;
  return t < .5 ? a + (b - a) * t : b - (b - a) * (1 - t);
}
// Endpoint normalization and trigonometric constants are per-cloud, not
// per-point.
class QuaternionInterpolation {
  Quat a_, b_;
  double dot_, theta_ = 0, inverse_sine_ = 0;

public:
  QuaternionInterpolation(Quat a, Quat b)
      : a_(a.normalized()), b_(b.normalized()) {
    dot_ = a_.dot(b_);
    if (dot_ < 0) {
      b_.coeffs() *= -1;
      dot_ = -dot_;
    }
    dot_ = std::clamp(dot_, -1., 1.);
    if (dot_ <= .9995) {
      theta_ = std::acos(dot_);
      inverse_sine_ = 1 / std::sin(theta_);
    }
  }
  Quat at(double alpha) const {
    Quat q;
    if (dot_ > .9995) {
      q.coeffs() = a_.coeffs() + alpha * (b_.coeffs() - a_.coeffs());
      q.normalize();
    } else
      q.coeffs() = (std::sin((1 - alpha) * theta_) * a_.coeffs() +
                    std::sin(alpha * theta_) * b_.coeffs()) *
                   inverse_sine_;
    return q;
  }
};
inline Quat interpolate(Quat a, Quat b, double alpha) {
  return QuaternionInterpolation(a, b).at(alpha);
}
struct Cloud {
  Points points;
  std::vector<double> offsets;
  double min_time = 0, max_time = 0;
  int64_t start = 0, end = 0;
  std::string frame;
};
inline void deskew(const Cloud &c, const Pose &start, const Pose &end,
                   const Pose &reference, Points &out) {
  double span = c.max_time - c.min_time;
  Quat inverse = reference.q.conjugate();
  const QuaternionInterpolation interpolation(start.q, end.q);
  for (size_t i = 0; i < c.points.size(); ++i) {
    double alpha = span <= 1e-9 ? 0 : (c.offsets[i] - c.min_time) / span;
    out.push_back(inverse * (interpolation.at(alpha) * c.points[i] + start.p +
                             alpha * (end.p - start.p) - reference.p));
  }
}
struct Scan {
  int64_t stamp = 0, start = 0;
  Points base, world, static_points;
  std::vector<uint8_t> states;
  Points ray_origins, ray_endpoints;
};

inline void deskew_rays(const Cloud & cloud, const Pose & start, const Pose & end,
                        const Pose & reference, std::size_t stride, Points & origins,
                        Points & endpoints) {
  const double span = cloud.max_time - cloud.min_time;
  const Quat inverse = reference.q.conjugate();
  const QuaternionInterpolation interpolation(start.q, end.q);
  for (std::size_t i = 0; i < cloud.points.size(); i += stride) {
    const double alpha = span <= 1e-9 ? 0.0 : (cloud.offsets[i] - cloud.min_time) / span;
    const Vec origin_world = start.p + alpha * (end.p - start.p);
    origins.push_back(inverse * (origin_world - reference.p));
    endpoints.push_back(inverse * (interpolation.at(alpha) * cloud.points[i] + origin_world - reference.p));
  }
}
struct Reducer {
  std::vector<std::vector<double>> ranges, z;
  std::vector<int> coverage;
  Scan reduce(const Points &points, const Pose &reference, const Config &c,
              int64_t start, int64_t stamp) {
    ranges.resize(c.rays);
    z.resize(c.rays);
    coverage.assign(c.rays, 0);
    for (auto &b : ranges)
      b.clear();
    for (auto &b : z)
      b.clear();
    Scan s;
    s.start = start;
    s.stamp = stamp;
    s.base.resize(c.rays);
    s.world.resize(c.rays);
    s.states.resize(c.rays);
    double half = c.fov * pi / 360;
    for (const auto &p : points) {
      if (!p.allFinite())
        continue;
      double r = std::sqrt(p.x() * p.x() + p.y() * p.y());
      if (r > c.max_range)
        continue;
      if (p.z() >= c.static_min_z && p.z() <= c.max_z)
        s.static_points.push_back(p);
      double a = std::atan2(p.y(), p.x());
      if (a < -half || a > half)
        continue;
      int bin = std::min(c.rays - 1,
                         static_cast<int>((a + half) / (2 * half) * c.rays));
      if (r >= c.coverage_min)
        ++coverage[bin];
      if (r > 0 && p.z() >= c.min_z && p.z() <= c.max_z) {
        ranges[bin].push_back(r);
        z[bin].push_back(p.z());
      }
    }
    for (int i = 0; i < c.rays; ++i) {
      double a = -half + (i + .5) * (2 * half / c.rays), r = c.max_range,
             height = 0;
      s.states[i] = coverage[i] >= c.min_coverage ? 1 : 0;
      if (static_cast<int>(ranges[i].size()) >= c.min_hits) {
        r = quantile(ranges[i], c.percentile);
        height = quantile(z[i], .5);
        s.states[i] = 2;
      }
      s.base[i] = Vec(r * std::cos(a), r * std::sin(a), height);
      s.world[i] = reference.apply(s.base[i]);
    }
    return s;
  }
};
struct Cbf {
  std::array<Vec, 128> front;
  std::array<Vec, 64> rear;
  std::array<Eigen::Vector2d, 64> rear_xy;
  std::array<uint8_t, 128> hits{};
  std::array<uint8_t, 64> rear_hits{};
  std::array<uint8_t, 64> rear_xyz_hits{};
  Cbf() {
    for (auto &p : front)
      p.setZero();
    for (auto &p : rear)
      p.setZero();
    for (auto &p : rear_xy)
      p.setZero();
  }
};
inline Cbf cbf(const Scan &s, const Config &c) {
  Cbf result;
  for (int i = 0; i < 128; ++i) {
    double best = std::numeric_limits<double>::infinity();
    for (int j = i * c.rays / 128; j < (i + 1) * c.rays / 128; ++j)
      if (s.states[j] == 2 && s.base[j].allFinite()) {
        double r = s.base[j].head<2>().norm();
        if (r < best) {
          best = r;
          result.front[i] = s.base[j];
          result.hits[i] = 1;
        }
      }
  }
  // 2D legacy static arc follows configured FOV; 3D uses a fixed rear
  // half-plane.
  std::array<std::vector<size_t>, 64> bins, xyz_bins;
  std::vector<double> ranges(s.static_points.size()),
      angles(s.static_points.size());
  double half = c.fov * pi / 360, span = 2 * pi - 2 * half;
  for (size_t j = 0; j < s.static_points.size(); ++j) {
    const auto &p = s.static_points[j];
    double x = p.x() - .3183, y = p.y() - .00482;
    ranges[j] = std::sqrt(x * x + y * y);
    angles[j] = std::atan2(y, x);
    if (!p.allFinite() || ranges[j] <= 0)
      continue;
    double arc = std::fmod(angles[j] - half + 2 * pi, 2 * pi);
    if (arc > 0 && arc < span)
      bins[std::min(63, int(arc / span * 64))].push_back(j);
    double rear_arc = std::fmod(angles[j] - pi / 2 + 2 * pi, 2 * pi);
    if (rear_arc > 0 && rear_arc < pi)
      xyz_bins[std::min(63, int(rear_arc / pi * 64))].push_back(j);
  }
  std::vector<double> values;
  for (int i = 0; i < 64; ++i) {
    auto select = [&](const std::vector<size_t> &ids) {
      values.clear();
      for (auto j : ids)
        values.push_back(ranges[j]);
      double target = quantile(values, c.percentile),
             best = std::numeric_limits<double>::infinity();
      size_t winner = ids[0];
      for (auto j : ids) {
        double d = std::abs(ranges[j] - target);
        if (d < best) {
          best = d;
          winner = j;
        }
      }
      return std::make_pair(target, winner);
    };
    std::pair<double, size_t> chosen_xy{};
    if (!bins[i].empty()) {
      auto chosen = select(bins[i]);
      chosen_xy = chosen;
      double a = angles[chosen.second];
      result.rear_xy[i] = Eigen::Vector2d(.3183 + chosen.first * std::cos(a),
                                          .00482 + chosen.first * std::sin(a));
      result.rear_hits[i] = 1;
    }
    if (!xyz_bins[i].empty()) {
      auto chosen = bins[i] == xyz_bins[i] ? chosen_xy : select(xyz_bins[i]);
      result.rear[i] = s.static_points[chosen.second];
      result.rear_xyz_hits[i] = 1;
    }
  }
  return result;
}
struct Projection {
  std::array<float, 1024> distances;
  std::array<uint8_t, 1024> validity{};
  Projection() { distances.fill(1); }
};
inline Projection project(const std::deque<Scan> &history, const Vec &current,
                          const Config &c) {
  Projection out;
  int frame = 0;
  for (const auto &s : history) {
    if (frame >= 4)
      break;
    std::vector<double> distance(c.world_bins, c.max_range);
    std::vector<uint8_t> valid(c.world_bins, 0);
    for (size_t i = 0; i < s.world.size(); ++i)
      if (s.states[i]) {
        double x = s.world[i].x() - current.x(),
               y = s.world[i].y() - current.y(), r = std::sqrt(x * x + y * y);
        if (!std::isfinite(r))
          continue;
        int bin = int((std::atan2(y, x) + pi) / (2 * pi) * c.world_bins) %
                  c.world_bins;
        distance[bin] =
            std::min(distance[bin],
                     s.states[i] == 2 ? std::min(r, c.max_range) : c.max_range);
        valid[bin] = 1;
      }
    for (int b = 0; b < 256; ++b) {
      int k = b / (256 / c.world_bins);
      out.distances[frame * 256 + b] = distance[k] / c.max_range;
      out.validity[frame * 256 + b] = valid[k];
    }
    ++frame;
  }
  return out;
}
inline int front_index(double yaw, int column) {
  int center = int((yaw + pi) / (2 * pi) * 256) % 256;
  return (center + column - 64 + 512) % 256;
}
} // namespace temporal
