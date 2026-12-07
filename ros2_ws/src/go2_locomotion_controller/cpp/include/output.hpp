#pragma once
#include "packet.hpp"
#include <atomic>
#include <functional>
#include <mutex>
namespace go2_control {
// Serializes the emergency latch with the final motor publication. An emergency
// service can only return after every earlier position write has completed.
class Output {
  std::mutex mutex_;

public:
  std::atomic<bool> emergency{false};
  void latch() {
    std::lock_guard<std::mutex> lock(mutex_);
    emergency = true;
  }
  bool write(Joints q, float kp, float kd, bool disabled,
             const std::function<bool(const Packet &)> &sink) {
    std::lock_guard<std::mutex> lock(mutex_);
    bool damping = emergency.load();
    auto p = packet(damping ? Joints{} : q, damping ? 0 : kp, damping ? 1 : kd,
                    damping);
    if (disabled && !damping)
      return true;
    return sink(p);
  }
};
inline void check_test_entry(const State &s, double now, bool rollover,
                             bool laid, bool standing) {
  if (!fresh(s, now) || rollover || !laid || standing)
    throw std::runtime_error("Inference test requires fresh, laid-down "
                             "hardware state without rollover");
}
} // namespace go2_control
