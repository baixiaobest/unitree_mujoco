#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace go2_cloud {
struct Field {
  std::string name;
  uint32_t offset;
  uint8_t datatype;
  uint32_t count;
  bool operator==(const Field &f) const {
    return name == f.name && offset == f.offset && datatype == f.datatype &&
           count == f.count;
  }
};
inline size_t field_size(uint8_t type) {
  switch (type) {
  case 1:
  case 2:
    return 1;
  case 3:
  case 4:
    return 2;
  case 5:
  case 6:
  case 7:
    return 4;
  case 8:
    return 8;
  default:
    throw std::runtime_error("Unsupported PointField datatype");
  }
}
class Layout {
public:
  std::vector<Field> fields;
  uint32_t step = 0;
  bool big = false;
  std::optional<Field> x, y, z, time;
  bool matches(const std::vector<Field> &f, uint32_t s, bool b) const {
    return initialized_ && f == fields && s == step && b == big;
  }
  void update(const std::vector<Field> &f, uint32_t s, bool b) {
    if (matches(f, s, b))
      return;
    Layout next;
    next.fields = f;
    next.step = s;
    next.big = b;
    for (auto &field : f) {
      auto size = field_size(field.datatype);
      if (field.offset > s || uint64_t(size) * field.count > s - field.offset)
        throw std::runtime_error("Point field exceeds point_step");
      if (field.name == "x")
        next.x = field;
      if (field.name == "y")
        next.y = field;
      if (field.name == "z")
        next.z = field;
    }
    for (auto name : {"t", "timestamp", "timestamps", "time", "time_stamp"}) {
      for (auto &field : f)
        if (field.name == name) {
          next.time = field;
          break;
        }
      if (next.time)
        break;
    }
    next.initialized_ = true;
    *this = std::move(next);
  }

private:
  bool initialized_ = false;
};
template <class T> inline T load(const uint8_t *p, bool big) {
  std::array<uint8_t, sizeof(T)> bytes;
  std::memcpy(bytes.data(), p, sizeof(T));
  const uint16_t one = 1;
  const bool host_big = *reinterpret_cast<const uint8_t *>(&one) == 0;
  if (big != host_big)
    std::reverse(bytes.begin(), bytes.end());
  T value;
  std::memcpy(&value, bytes.data(), sizeof(T));
  return value;
}
inline double number(const uint8_t *point, const Field &f, bool big) {
  auto p = point + f.offset;
  switch (f.datatype) {
  case 1:
    return load<int8_t>(p, big);
  case 2:
    return load<uint8_t>(p, big);
  case 3:
    return load<int16_t>(p, big);
  case 4:
    return load<uint16_t>(p, big);
  case 5:
    return load<int32_t>(p, big);
  case 6:
    return load<uint32_t>(p, big);
  case 7:
    return load<float>(p, big);
  case 8:
    return load<double>(p, big);
  default:
    throw std::runtime_error("Unsupported point field");
  }
}
// Avoid promotion of the usual FLOAT32 XYZ fields in the filtering path.
inline float coordinate(const uint8_t *p, const Field &f, bool big) {
  return f.datatype == 7 ? load<float>(p + f.offset, big)
                         : static_cast<float>(number(p, f, big));
}
class View {
public:
  const Layout &layout;
  const std::vector<uint8_t> &data;
  uint32_t width, height;
  size_t row;
  View(const Layout &l, const std::vector<uint8_t> &d, uint32_t w, uint32_t h,
       uint32_t r)
      : layout(l), data(d), width(w), height(h),
        row(r ? r : uint64_t(w) * l.step) {
    if (row < uint64_t(w) * l.step || uint64_t(row) * h > d.size())
      throw std::runtime_error("Invalid row_step or truncated point buffer");
    if (w && h && !l.step)
      throw std::runtime_error("Zero point_step");
  }
  size_t size() const { return size_t(width) * height; }
  const uint8_t *point(size_t i) const {
    return data.data() + (i / width) * row + (i % width) * layout.step;
  }
};
inline std::optional<double> scan_duration(const View &view, double interval) {
  if (!view.layout.time || !view.size() || !std::isfinite(interval) ||
      interval <= 0)
    return {};
  const auto &field = *view.layout.time;
  if (!field.count)
    return {};
  double minimum = std::numeric_limits<double>::infinity(), maximum = -minimum;
  for (size_t i = 0; i < view.size(); ++i) {
    // Python flattens a multi-element time field; preserve that behavior.
    for (uint32_t j = 0; j < field.count; ++j) {
      auto element = field;
      element.offset += j * field_size(field.datatype);
      double v = number(view.point(i), element, view.layout.big);
      if (std::isfinite(v)) {
        minimum = std::min(minimum, v);
        maximum = std::max(maximum, v);
      }
    }
  }
  double span = maximum - minimum;
  if (!std::isfinite(span) || span <= 0)
    return {};
  double scale = 1, best = std::numeric_limits<double>::infinity();
  for (double candidate : {1., 1e-3, 1e-6, 1e-9}) {
    double score = std::abs(std::log10(span * candidate / interval));
    if (score < best) {
      scale = candidate;
      best = score;
    }
  }
  double duration = std::max(maximum, 0.) * scale;
  if (!std::isfinite(duration) || std::nearbyint(duration * 1e9) >= 0x1p63) return {};
  return duration;
}
struct Transform {
  std::array<float, 9> rotation;
  std::array<float, 3> translation{.3183f, .00482f, -.1f};
  static Transform from_degrees(const std::array<double, 3> &rpy) {
    constexpr double radians = 3.14159265358979323846 / 180.;
    double r = rpy[0] * radians, p = rpy[1] * radians, y = rpy[2] * radians;
    double cr = std::cos(r), sr = std::sin(r), cp = std::cos(p),
           sp = std::sin(p), cy = std::cos(y), sy = std::sin(y);
    Transform t;
    t.rotation = {float(cy * cp),
                  float(cy * sp * sr - sy * cr),
                  float(cy * sp * cr + sy * sr),
                  float(sy * cp),
                  float(sy * sp * sr + cy * cr),
                  float(sy * sp * cr - cy * sr),
                  float(-sp),
                  float(cp * sr),
                  float(cp * cr)};
    return t;
  }
  bool removes(float x, float y, float z) const {
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
      return false;
    const auto &r = rotation;
    float bx = r[0] * x + r[1] * y + r[2] * z + translation[0];
    float by = r[3] * x + r[4] * y + r[5] * z + translation[1];
    float bz = r[6] * x + r[7] * y + r[8] * z + translation[2];
    // Leave 5 cm in front of the LiDAR origin (x = 0.3183 m) unmasked.
    return bx >= -.4f && bx <= .2683f && by >= -.4f && by <= .4f && bz >= -.38f &&
           bz <= .3f;
  }
};
struct Filtered {
  std::vector<uint8_t> data;
  uint32_t width;
  size_t removed;
};
inline Filtered filter(const View &view, const Transform &transform) {
  const auto &l = view.layout;
  if (!l.x || !l.y || !l.z || l.x->count != 1 || l.y->count != 1 ||
      l.z->count != 1)
    throw std::runtime_error("Missing or non-scalar XYZ fields");
  std::vector<uint8_t> keep(view.size());
  size_t count = 0;
  for (size_t i = 0; i < view.size(); ++i) {
    auto p = view.point(i);
    keep[i] = !transform.removes(coordinate(p, *l.x, l.big),
                                 coordinate(p, *l.y, l.big),
                                 coordinate(p, *l.z, l.big));
    count += keep[i];
  }
  if (count > std::numeric_limits<uint32_t>::max() ||
      uint64_t(count) * l.step > std::numeric_limits<uint32_t>::max())
    throw std::runtime_error("Filtered row exceeds ROS row_step range");
  Filtered out;
  out.width = uint32_t(count);
  out.removed = view.size() - count;
  out.data.resize(count * l.step);
  size_t dest = 0;
  for (size_t i = 0; i < view.size(); ++i)
    if (keep[i]) {
      std::memcpy(out.data.data() + dest, view.point(i), l.step);
      dest += l.step;
    }
  return out;
}
class Offset {
public:
  double window = 5., quantile = .05;
  size_t count = 0;
  std::optional<double> value;
  int64_t update(int64_t remote, int64_t receive,
                 std::optional<double> duration) {
    auto nanoseconds = [](double seconds) -> std::optional<int64_t> {
      double ns = std::nearbyint(seconds * 1e9);
      // INT64_MAX rounds to 2^63 as double; use an exclusive upper bound.
      if (!std::isfinite(ns) || ns < -0x1p63 || ns >= 0x1p63)
        return {};
      return static_cast<int64_t>(ns);
    };
    auto fits = [](__int128 n) { return n >= INT64_MIN && n <= INT64_MAX; };
    int64_t end = remote;
    if (duration && *duration >= 0) {
      auto ns = nanoseconds(*duration);
      if (ns) {
        __int128 candidate = __int128(remote) + *ns;
        if (fits(candidate) && fits(__int128(receive) - candidate))
          end = int64_t(candidate);
      }
    }
    // Invalid scan-end timing falls back to the original header timestamp.
    samples_.emplace_back(receive, double(__int128(receive) - end) * 1e-9);
    auto window_ns = nanoseconds(window);
    __int128 cutoff =
        window_ns ? __int128(receive) - *window_ns : __int128(INT64_MIN);
    int64_t oldest = cutoff < INT64_MIN   ? INT64_MIN
                     : cutoff > INT64_MAX ? INT64_MAX
                                          : int64_t(cutoff);
    while (!samples_.empty() && samples_.front().first < oldest)
      samples_.pop_front();
    values_.clear();
    for (auto &p : samples_)
      values_.push_back(p.second);
    size_t k = size_t(std::floor((values_.size() - 1) * quantile));
    std::nth_element(values_.begin(), values_.begin() + k, values_.end());
    value = values_[k];
    ++count;
    auto offset_ns = nanoseconds(*value);
    if (!offset_ns || !fits(__int128(remote) + *offset_ns))
      return std::max<int64_t>(0, receive);
    return std::max<int64_t>(0, int64_t(__int128(remote) + *offset_ns));
  }

private:
  std::deque<std::pair<int64_t, double>> samples_;
  std::vector<double> values_;
};
} // namespace go2_cloud
