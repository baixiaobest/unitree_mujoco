#pragma once
#include "core.hpp"
#include <cstring>
#include <memory>
#include <sensor_msgs/msg/point_cloud2.hpp>
namespace temporal {
class Decoder {
  using Field = sensor_msgs::msg::PointField;
  struct Layout {
    std::vector<Field> fields;
    uint32_t step;
    bool big;
    std::string time_field;
    std::array<Field, 4> selected;
  };
  std::unique_ptr<Layout> layout_;
  static size_t size(uint8_t t) {
    switch (t) {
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
      throw std::invalid_argument("Unsupported point datatype");
    }
  }
  template <class T> static double value(const uint8_t *p, bool swap) {
    std::array<uint8_t, sizeof(T)> bytes;
    std::memcpy(bytes.data(), p, sizeof(T));
    if (swap)
      std::reverse(bytes.begin(), bytes.end());
    T v;
    std::memcpy(&v, bytes.data(), sizeof(T));
    return v;
  }
  static double read(const uint8_t *p, uint8_t t, bool swap) {
    switch (t) {
    case 1:
      return value<int8_t>(p, swap);
    case 2:
      return value<uint8_t>(p, swap);
    case 3:
      return value<int16_t>(p, swap);
    case 4:
      return value<uint16_t>(p, swap);
    case 5:
      return value<int32_t>(p, swap);
    case 6:
      return value<uint32_t>(p, swap);
    case 7:
      return value<float>(p, swap);
    case 8:
      return value<double>(p, swap);
    default:
      throw std::invalid_argument("Unsupported point datatype");
    }
  }

public:
  size_t layout_builds = 0, decode_count = 0;
  Cloud decode(const sensor_msgs::msg::PointCloud2 &msg,
               const std::string &time_field, double scale,
               const std::string &fallback) {
    ++decode_count;
    if (!msg.width || !msg.height || !msg.point_step)
      throw std::invalid_argument("Empty cloud");
    if (!layout_ || msg.fields != layout_->fields ||
        msg.point_step != layout_->step || msg.is_bigendian != layout_->big ||
        time_field != layout_->time_field) {
      // Build a complete candidate before replacing the last valid layout.
      // Validation or allocation failures must leave both key and selections
      // intact.
      auto candidate = std::make_unique<Layout>();
      candidate->fields = msg.fields;
      candidate->step = msg.point_step;
      candidate->big = msg.is_bigendian;
      candidate->time_field = time_field;
      std::array<std::string, 4> names = {"x", "y", "z", time_field};
      for (size_t i = 0; i < 4; ++i) {
        auto it =
            std::find_if(msg.fields.begin(), msg.fields.end(),
                         [&](const Field &f) { return f.name == names[i]; });
        if (it == msg.fields.end() || it->count != 1 ||
            uint64_t(it->offset) + size(it->datatype) > msg.point_step)
          throw std::invalid_argument("Missing or invalid XYZ/time field");
        candidate->selected[i] = *it;
      }
      layout_.swap(
          candidate); // noexcept commit of key and selections together.
      ++layout_builds;
    }
    uint64_t packed = uint64_t(msg.width) * msg.point_step,
             row = msg.row_step ? msg.row_step : packed;
    if (row < packed || row > msg.data.size() / msg.height)
      throw std::invalid_argument("Invalid cloud row layout or truncated data");
    uint16_t native = 1;
    bool swap =
        msg.is_bigendian != (*reinterpret_cast<uint8_t *>(&native) == 0);
    Cloud c;
    c.frame = msg.header.frame_id.empty() ? fallback : msg.header.frame_id;
    c.points.reserve(uint64_t(msg.width) * msg.height);
    c.offsets.reserve(c.points.capacity());
    for (uint32_t r = 0; r < msg.height; ++r)
      for (uint32_t col = 0; col < msg.width; ++col) {
        const uint8_t *p =
            msg.data.data() + r * row + uint64_t(col) * msg.point_step;
        std::array<double, 4> v;
        for (int j = 0; j < 4; ++j)
          v[j] = read(p + layout_->selected[j].offset,
                      layout_->selected[j].datatype, swap);
        if (!std::all_of(v.begin(), v.end(),
                         [](double x) { return std::isfinite(x); }))
          continue;
        double offset = v[3] * scale;
        if (!std::isfinite(offset) || offset < -1e-6)
          throw std::invalid_argument("Invalid per-point time offset");
        c.points.emplace_back(v[0], v[1], v[2]);
        c.offsets.push_back(std::max(0., offset));
      }
    if (c.points.empty())
      throw std::invalid_argument("No finite XYZ/time samples");
    auto bounds = std::minmax_element(c.offsets.begin(), c.offsets.end());
    c.min_time = *bounds.first;
    c.max_time = *bounds.second;
    int64_t stamp =
        int64_t(msg.header.stamp.sec) * 1000000000 + msg.header.stamp.nanosec;
    c.start = point_stamp(stamp, c.min_time);
    c.end = point_stamp(stamp, c.max_time);
    return c;
  }
};
} // namespace temporal
