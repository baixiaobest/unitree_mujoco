#pragma once
#include "core.hpp"
#include <cstring>
#include <unitree/idl/go2/LowCmd_.hpp>
namespace go2_control {
using Packet = unitree_go::msg::dds_::LowCmd_;
static_assert(sizeof(Packet) == 812, "Unexpected Go2 LowCmd wire layout");
inline Packet packet(Joints q, float kp, float kd, bool damping = false) {
  if (!damping)
    q = clamp(q);
  Packet p{};
  p.head()[0] = 0xfe;
  p.head()[1] = 0xef;
  p.level_flag() = 0xff;
  // Explicit Python-compatible little-endian CRC packing, independent of C++
  // padding.
  std::array<uint32_t, 203> words{};
  words[0] = 0x00ffeffe;
  for (int i = 0; i < 12; ++i) {
    auto &m = p.motor_cmd()[i];
    m.mode() = 1;
    m.q() = q[i];
    m.dq() = 0;
    m.tau() = 0;
    m.kp() = kp;
    m.kd() = kd;
    size_t j = 6 + 9 * i;
    words[j] = 1;
    float values[]{q[i], 0, 0, kp, kd};
    for (int k = 0; k < 5; ++k)
      std::memcpy(&words[j + 1 + k], &values[k], 4);
  }
  p.crc() = crc(words.data(), 202);
  return p;
}
} // namespace go2_control
