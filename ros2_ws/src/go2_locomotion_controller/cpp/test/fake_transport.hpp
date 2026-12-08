#pragma once
// Compiled only into the non-installed test executable. No DDS initialization,
// robot service calls or motor sockets are possible in this implementation.
#include "core.hpp"
#include "packet.hpp"
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>
namespace go2_control {
class Transport {
  std::mutex mutex_;
public:
  Transport(int, const std::string &) {}
  State state() {
    State s;
    int tipped = 0;
    float age = 0, speed = 0;
    std::ifstream input(std::getenv("GO2_FAKE_STATE"));
    input >> age >> tipped >> speed;
    s.received = std::chrono::duration<double>(
                     std::chrono::steady_clock::now().time_since_epoch())
                     .count() -
                 age;
    s.q = lay[2];
    s.accel = {0, 0, 9.81};
    s.tick = 100;
    s.velocity[0] = speed;
    if (tipped)
      s.quat = {0, 1, 0, 0};
    return s;
  }
  bool write(const Packet &p) {
    std::lock_guard<std::mutex> l(mutex_);
    std::ofstream out(std::getenv("GO2_FAKE_PACKETS"), std::ios::app);
    out << p.motor_cmd()[0].kp() << ' ' << p.motor_cmd()[0].kd() << ' '
        << p.motor_cmd()[0].q() << '\n';
    return bool(out);
  }
  void release_mode(const std::atomic<bool> &) {}
};
} // namespace go2_control
