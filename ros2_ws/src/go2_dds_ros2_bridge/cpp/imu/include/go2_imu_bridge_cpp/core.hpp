#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>
namespace go2_imu {
using Vec = std::array<double, 3>;
using Quat = std::array<double, 4>; // w,x,y,z
inline bool finite(const Vec &v) {
  return std::all_of(v.begin(), v.end(),
                     [](double x) { return std::isfinite(x); });
}
inline Vec calibrate(Vec v, const Vec &bias, const Vec &scale) {
  for (size_t i = 0; i < 3; ++i)
    v[i] = (v[i] - bias[i]) * scale[i];
  return v;
}
inline std::optional<Quat> normalize(Quat q) {
  double n = 0;
  for (auto v : q) {
    if (!std::isfinite(v))
      return {};
    n += v * v;
  }
  n = std::sqrt(n);
  if (n <= 1e-9)
    return {};
  for (auto &v : q)
    v /= n;
  return q;
}
inline Quat multiply(const Quat &a, const Quat &b) {
  return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
          a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
          a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
          a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
}
inline Vec rotate(const Quat &q, const Vec &v) {
  auto p =
      multiply(multiply(q, {0, v[0], v[1], v[2]}), {q[0], -q[1], -q[2], -q[3]});
  return {p[1], p[2], p[3]};
}
class TickClock {
public:
  bool producer_reset = false;
  int64_t stamp(uint32_t raw, int64_t receive) {
    producer_reset = false;
    if (last_tick_ && raw < *last_tick_) {
      if (uint64_t(*last_tick_) - raw > (uint64_t(1) << 31))
        epoch_ += (uint64_t(1) << 32);
      else {
        epoch_ = 0;
        reset_offset();
        producer_reset = true;
      }
    }
    last_tick_ = raw;
    int64_t tick = int64_t(epoch_ + raw) * 1000000;
    if (last_sample_ && receive < *last_sample_)
      reset_offset();
    if (!last_sample_ || receive - *last_sample_ >= 10000000) {
      samples_.emplace_back(receive, receive - tick);
      last_sample_ = receive;
    }
    while (!samples_.empty() && samples_.front().first < receive - 5000000000LL)
      samples_.pop_front();
    if (!offset_ || receive - *last_update_ >= 100000000) {
      values_.clear();
      for (auto &p : samples_)
        values_.push_back(p.second);
      auto k = size_t(std::floor((values_.size() - 1) * 0.05));
      std::nth_element(values_.begin(), values_.begin() + k, values_.end());
      offset_ = values_[k];
      last_update_ = receive;
    }
    int64_t result = tick + *offset_;
    if (last_stamp_)
      result = std::max(result, *last_stamp_);
    last_stamp_ = result;
    return result;
  }

private:
  void reset_offset() {
    samples_.clear();
    last_sample_.reset();
    last_update_.reset();
    offset_.reset();
  }
  std::optional<uint32_t> last_tick_;
  uint64_t epoch_ = 0;
  std::optional<int64_t> last_sample_, last_update_, offset_, last_stamp_;
  std::deque<std::pair<int64_t, int64_t>> samples_;
  std::vector<int64_t> values_;
};
class MotionIntegrator {
public:
  Vec position{0, 0, 0};
  Quat orientation{1, 0, 0, 0};
  void reset_time() {
    stamp_.reset();
    sequence_.reset();
  }
  bool update(int64_t stamp, uint64_t sequence, const Vec &linear,
              const Vec &angular) {
    if ((sequence_ && sequence <= *sequence_) || !finite(linear) ||
        !finite(angular))
      return false;
    if (stamp_) {
      double dt = (stamp - *stamp_) * 1e-9;
      if (dt < 0)
        return false;
      if (dt > 0 && dt <= 0.2) {
        double speed =
            std::sqrt(angular_[0] * angular_[0] + angular_[1] * angular_[1] +
                      angular_[2] * angular_[2]);
        double a = speed * dt * 0.25,
               scale = speed > 1e-9 ? std::sin(a) / speed : 0.25 * dt;
        Quat half{speed > 1e-9 ? std::cos(a) : 1., scale * angular_[0],
                  scale * angular_[1], scale * angular_[2]};
        auto mid = multiply(orientation, half);
        auto world = rotate(mid, linear_);
        for (size_t i = 0; i < 3; ++i)
          position[i] += dt * world[i];
        orientation = *normalize(multiply(mid, half));
      }
    }
    stamp_ = stamp;
    sequence_ = sequence;
    linear_ = linear;
    angular_ = angular;
    return true;
  }

private:
  std::optional<int64_t> stamp_;
  std::optional<uint64_t> sequence_;
  Vec linear_{}, angular_{};
};
} // namespace go2_imu
