#pragma once
#include "core.hpp"
#include "packet.hpp"
#include <atomic>
#include <memory>
#include <string>
namespace go2_control {
class Transport {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  Transport(int domain, const std::string &interface);
  ~Transport();
  State state();
  bool write(const Packet &packet);
  void release_mode(const std::atomic<bool> &stop);
};
} // namespace go2_control
