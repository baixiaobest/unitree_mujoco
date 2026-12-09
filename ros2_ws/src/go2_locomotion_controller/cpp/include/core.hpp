#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
namespace go2_control {
using Joints = std::array<float, 12>;
using Vec = std::array<float, 3>;
using Frame = std::array<float, 48>;
constexpr std::array<int, 12> mapping{3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8};
constexpr Joints offset{.1f, -.1f, .1f,   -.1f,  .8f,   .8f,
                        1,   1,    -1.5f, -1.5f, -1.5f, -1.5f};
constexpr Joints lower{-1.0472f, -1.5708f, -2.7227f, -1.0472f,
                       -1.5708f, -2.7227f, -1.0472f, -.5236f,
                       -2.7227f, -1.0472f, -.5236f,  -2.7227f};
constexpr Joints upper{1.0472f, 3.4907f, -.83776f, 1.0472f, 3.4907f, -.83776f,
                       1.0472f, 4.5379f, -.83776f, 1.0472f, 4.5379f, -.83776f};
constexpr std::array<Joints, 3> stand{
    {{0, 1.36f, -2.65f, 0, 1.36f, -2.65f, -.2f, 1.36f, -2.65f, .2f, 1.36f,
      -2.65f},
     {0, .5f, -1.3f, 0, .5f, -1.3f, 0, 1, -1.2f, 0, 1, -1.2f},
     {-.1f, .5f, -1.3f, .1f, .5f, -1.3f, -.1f, 1, -1.2f, .1f, 1, -1.2f}}};
constexpr std::array<Joints, 3> lay{
    {{0, .9f, -1.8f, 0, .9f, -1.8f, 0, .9f, -1.8f, 0, .9f, -1.8f},
     {0, 1.2f, -2, 0, 1.2f, -2, -.3f, 1.2f, -2.4f, .3f, 1.2f, -2.4f},
     {0, 1.45f, -2.55f, 0, 1.45f, -2.55f, -.305f, 1.283f, -2.70f, .291f, 1.333f, -2.70f}}};
struct State {
  Joints q{}, dq{};
  std::array<float, 4> quat{1, 0, 0, 0};
  Vec gyro{}, accel{}, velocity{};
  uint32_t tick = 0;
  double received = -1;
};
inline Vec gravity(const std::array<float, 4> &q) {
  // Exactly the Python quat_rotate_inverse algebra, including non-unit inputs.
  return {2 * (q[0] * q[2] - q[1] * q[3]), -2 * (q[0] * q[1] + q[2] * q[3]),
          1 - 2 * q[0] * q[0] - 2 * q[3] * q[3]};
}
inline bool tipped(const State &s) {
  double n = 0;
  for (float v : s.quat)
    n += double(v) * v;
  return !std::isfinite(n) || n <= 1e-12 ||
         1 - 2 *
                     (double(s.quat[1]) * s.quat[1] +
                      double(s.quat[2]) * s.quat[2]) /
                     n <
             std::cos(75 * 3.141592653589793 / 180);
}
inline bool fresh(const State &s, double now) {
  return s.received >= 0 && now - s.received <= .2;
}
inline bool stationary(const State &s) {
  double v = 0, w = 0;
  for (int i = 0; i < 3; ++i) {
    v += s.velocity[i] * s.velocity[i];
    w += s.gyro[i] * s.gyro[i];
  }
  return std::sqrt(v) <= .15 && std::sqrt(w) <= .35;
}
inline Joints clamp(Joints a) {
  for (int i = 0; i < 12; ++i) {
    if (!std::isfinite(a[i]))
      throw std::runtime_error("nonfinite motor target");
    a[i] = std::clamp(a[i], lower[i], upper[i]);
  }
  return a;
}
inline Joints targets(const Joints &a) {
  Joints q{};
  for (int i = 0; i < 12; ++i)
    q[mapping[i]] = .25f * a[i] + offset[i];
  return clamp(q);
}
inline Joints trajectory(const Joints &start, bool up, float progress) {
  progress = std::clamp(progress, 0.f, 1.f);
  int phase = std::min(2, int(progress * 3));
  float t = (progress - float(phase) / 3) * 3;
  const auto &poses = up ? stand : lay;
  const auto &a = phase ? poses[phase - 1] : start;
  Joints out{};
  for (int i = 0; i < 12; ++i)
    out[i] = (1 - t) * a[i] + t * poses[phase][i];
  return out;
}
inline Frame observation(const State &s, const Joints &action, const Vec &cmd) {
  Frame f{};
  std::copy(action.begin(), action.end(), f.begin());
  std::copy(s.gyro.begin(), s.gyro.end(), f.begin() + 12);
  std::copy(s.accel.begin(), s.accel.end(), f.begin() + 15);
  for (int i = 0; i < 12; ++i) {
    f[18 + i] = s.q[mapping[i]] - offset[i];
    f[30 + i] = s.dq[mapping[i]];
  }
  auto g = gravity(s.quat);
  std::copy(g.begin(), g.end(), f.begin() + 42);
  std::copy(cmd.begin(), cmd.end(), f.begin() + 45);
  for (float v : f)
    if (!std::isfinite(v))
      throw std::runtime_error("nonfinite observation");
  return f;
}
class History {
  size_t horizon_, head_ = 0;
  bool initialized_ = false;
  std::vector<Frame> frames_;
  std::vector<float> contiguous_;

public:
  explicit History(size_t n) : horizon_(n), frames_(n), contiguous_(n * 48) {
    if (!n || n > 10000)
      throw std::runtime_error("invalid policy horizon");
  }
  const float *append(const Frame &f) {
    if (!initialized_) {
      std::fill(frames_.begin(), frames_.end(), f);
      initialized_ = true;
    } else {
      frames_[head_] = f;
      head_ = (head_ + 1) % horizon_;
    }
    for (size_t i = 0; i < horizon_; ++i)
      std::copy(frames_[(head_ + i) % horizon_].begin(),
                frames_[(head_ + i) % horizon_].end(),
                contiguous_.begin() + i * 48);
    return contiguous_.data();
  }
};
class Commands {
  Vec target_{};
  double resample_ = -1, last_ = -1;

public:
  Vec value{};
  int mode = 0;
  bool set_mode(int requested, double now, double nav_at) {
    if (requested != 0 && requested != 1)
      return false;
    if (requested == mode)
      return true;
    if (requested == 1 && (nav_at < 0 || now - nav_at > .5))
      return false;
    mode = requested;
    if (mode == 0) {
      value = {};
      target_ = {};
      resample_ = -1;
      last_ = -1;
    }
    return true;
  }
  void update(double now, const std::array<float, 4> &axes,
              bool joy_fresh, const Vec &nav, double nav_at) {
    if (resample_ < 0 || now - resample_ > .05) {
      resample_ = now;
      target_ = {-axes[1] * 1.5f, -axes[0] * 1.5f, -axes[2] * 1.5f};
      if (!joy_fresh)
        target_ = {};
      if (std::hypot(target_[0], target_[1]) < .1)
        target_[0] = target_[1] = 0;
      if (std::abs(target_[2]) < .1)
        target_[2] = 0;
    }
    if (mode == 1 && nav_at >= 0 && now - nav_at <= .5) {
      value = nav;
      return;
    }
    if (mode == 1) {
      mode = 0;
      value = {};
    }
    double dt = last_ < 0 ? .05 : std::max(1e-6, now - last_);
    last_ = now;
    float alpha = float(dt / (.5 + dt));
    for (int i = 0; i < 3; ++i)
      value[i] += (target_[i] - value[i]) * alpha;
    if (!joy_fresh) {
      target_ = {};
      value = {};
    }
  }
};
// Unitree CRC32, polynomial 0x04c11db7, over native 32-bit packet words.
inline uint32_t crc(const uint32_t *data, size_t words) {
  uint32_t c = 0xffffffff;
  for (size_t i = 0; i < words; ++i) {
    uint32_t d = data[i];
    for (int b = 0; b < 32; ++b) {
      bool high = c & 0x80000000;
      c <<= 1;
      if (high)
        c ^= 0x04c11db7;
      if (d & 0x80000000)
        c ^= 0x04c11db7;
      d <<= 1;
    }
  }
  return c;
}
} // namespace go2_control
