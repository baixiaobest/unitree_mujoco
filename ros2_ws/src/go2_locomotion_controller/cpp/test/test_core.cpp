#include "core.hpp"
#include <gtest/gtest.h>
using namespace go2_control;
TEST(Core, MappingAndLimits) {
  Joints a{};
  auto q = targets(a);
  for (int i = 0; i < 12; ++i)
    EXPECT_FLOAT_EQ(q[mapping[i]], offset[i]);
  a.fill(1e6);
  q = targets(a);
  EXPECT_EQ(q, upper);
  a[0] = NAN;
  EXPECT_THROW(targets(a), std::runtime_error);
}
TEST(Core, GravityAndRollover) {
  State s;
  EXPECT_EQ(gravity(s.quat), (Vec{0, 0, -1}));
  EXPECT_FALSE(tipped(s));
  s.quat = {0, 1, 0, 0};
  EXPECT_TRUE(tipped(s));
  EXPECT_EQ(gravity(s.quat), (Vec{0, 0, 1}));
  s.quat = {0, 0, 0, 0};
  EXPECT_TRUE(tipped(s));
  s.quat[0] = NAN;
  EXPECT_TRUE(tipped(s));
}
TEST(Core, ObservationHistory) {
  State s;
  for (int i = 0; i < 12; ++i) {
    s.q[i] = i;
    s.dq[i] = 2 * i;
  }
  Joints a{};
  a[0] = .4;
  auto f = observation(s, a, {1, 2, 3});
  EXPECT_FLOAT_EQ(f[0], .4);
  EXPECT_FLOAT_EQ(f[18], 3 - .1f);
  EXPECT_FLOAT_EQ(f[30], 6);
  EXPECT_FLOAT_EQ(f[44], -1);
  EXPECT_FLOAT_EQ(f[45], 1);
  History h(3);
  auto p = h.append(f);
  for (int i = 0; i < 3; ++i)
    EXPECT_FLOAT_EQ(p[i * 48], .4);
  f[0] = 2;
  p = h.append(f);
  EXPECT_FLOAT_EQ(p[0], .4);
  EXPECT_FLOAT_EQ(p[96], 2);
  f[0] = 3;
  h.append(f);
  f[0] = 4;
  p = h.append(f);
  EXPECT_FLOAT_EQ(p[0], 2);
  EXPECT_FLOAT_EQ(p[48], 3);
  EXPECT_FLOAT_EQ(p[96], 4);
}
TEST(Core, Trajectories) {
  Joints start{};
  EXPECT_EQ(trajectory(start, true, 0), start);
  for (int phase = 1; phase <= 3; ++phase) {
    auto q = trajectory(start, true, float(phase) / 3);
    for (int i = 0; i < 12; ++i)
      EXPECT_NEAR(q[i], stand[phase - 1][i], 1e-6);
  }
  auto end = clamp(trajectory(start, false, 1));
  auto expected = clamp(lay[2]);
  for (int i = 0; i < 12; ++i)
    EXPECT_NEAR(end[i], expected[i], 1e-6);
}
TEST(Core, Commands) {
  Commands c;
  std::array<float, 4> a{0, -1, 0, 0};
  c.update(1, a, true, {}, -1);
  EXPECT_NEAR(c.value[0], 1.5 * .05 / .55, 1e-6);
  c.update(1.02, a, false, {}, -1);
  EXPECT_EQ(c.value, Vec{});
  ASSERT_TRUE(c.set_mode(1, 1.1, 1.1));
  c.update(1.1, a, true, {.5, .2, .1}, 1.1);
  EXPECT_EQ(c.mode, 1);
  EXPECT_EQ(c.value, (Vec{.5, .2, .1}));
  c.update(2, a, true, {}, 1.1);
  EXPECT_EQ(c.mode, 0);
}
TEST(Core, ExplicitModeRequestsValidateAndClearNavigation) {
  Commands c;
  EXPECT_FALSE(c.set_mode(7, 1, 1));
  EXPECT_FALSE(c.set_mode(1, 1, -1));
  EXPECT_TRUE(c.set_mode(1, 1, 1));
  EXPECT_TRUE(c.set_mode(1, 2, 1)); // idempotent even after command age changes
  c.value = {.5f, .2f, .1f};
  EXPECT_TRUE(c.set_mode(0, 2, 1));
  EXPECT_EQ(c.value, Vec{});
  EXPECT_TRUE(c.set_mode(0, 2, -1));
}
TEST(Core, StateGuards) {
  State s;
  EXPECT_FALSE(fresh(s, 1));
  s.received = 1;
  EXPECT_TRUE(fresh(s, 1.1));
  EXPECT_FALSE(fresh(s, 1.3));
  EXPECT_TRUE(stationary(s));
  s.gyro[1] = .4;
  EXPECT_FALSE(stationary(s));
  s.gyro = {};
  s.velocity[0] = NAN;
  EXPECT_FALSE(stationary(s));
}
TEST(Core, CRC) {
  uint32_t words[]{0x12345678, 0xabcdef01};
  EXPECT_EQ(crc(words, 2), 0x824a0b7eu);
}
