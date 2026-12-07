#pragma once
#include "core.hpp"
#include "packet.hpp"
#include <atomic>
#include <functional>
#include <memory>
#include <string>
namespace go2_control {
class Transport {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  Transport(int domain, const std::string &interface,
            std::function<void(Vec)> navigation,
            std::function<void(bool)> posture);
  ~Transport();
  State state();
  bool write(const Packet &packet);
  void release_mode(const std::atomic<bool> &stop);
  void publish(int mode, int posture, const Vec &command);
  bool motion(uint32_t tick, uint64_t sequence, const Vec &linear,
              const Vec &angular, int source);
};
} // namespace go2_control
