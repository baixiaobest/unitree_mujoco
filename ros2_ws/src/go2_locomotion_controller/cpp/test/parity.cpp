#include "core.hpp"
#include "packet.hpp"
extern "C" void native_frame(const float *data, float *out) {
  go2_control::State s;
  int k = 0;
  for (auto *array : {&s.q, &s.dq})
    for (float &v : *array)
      v = data[k++];
  for (float &v : s.quat)
    v = data[k++];
  for (float &v : s.gyro)
    v = data[k++];
  for (float &v : s.accel)
    v = data[k++];
  go2_control::Joints a;
  for (float &v : a)
    v = data[k++];
  go2_control::Vec c;
  for (float &v : c)
    v = data[k++];
  auto f = go2_control::observation(s, a, c);
  std::copy(f.begin(), f.end(), out);
}
extern "C" unsigned native_packet(const float *action, float kp, float kd,
                                  float *positions) {
  go2_control::Joints a;
  std::copy_n(action, 12, a.begin());
  auto p = go2_control::packet(go2_control::targets(a), kp, kd);
  for (int i = 0; i < 12; ++i)
    positions[i] = p.motor_cmd()[i].q();
  return p.crc();
}
extern "C" void native_trajectory(const float *start, int up, float t,
                                  float *out) {
  go2_control::Joints a;
  std::copy_n(start, 12, a.begin());
  auto q = go2_control::trajectory(a, up, t);
  std::copy(q.begin(), q.end(), out);
}
