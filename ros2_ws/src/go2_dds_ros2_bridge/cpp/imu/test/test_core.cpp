#include "go2_imu_bridge_cpp/config.hpp"
#include "go2_imu_bridge_cpp/core.hpp"
#include <gtest/gtest.h>
#include <limits>
using namespace go2_imu;
TEST(TickClock, StartupAndJitter) {
  TickClock clock;
  const int64_t start = 10000000000LL;
  EXPECT_EQ(clock.stamp(100, start), start);
  for (uint32_t i = 1; i < 5000; ++i) {
    auto expected = start + int64_t(i) * 2000000;
    auto got = clock.stamp(100 + 2 * i, expected + (i % 5) * 100000);
    EXPECT_GE(got, expected);
    EXPECT_LE(got, expected + 400000);
  }
}
TEST(TickClock, WrapResetAndHostRollback) {
  TickClock c;
  auto first = c.stamp(0xfffffffe, 10000000000LL);
  EXPECT_EQ(c.stamp(0, 10002000000LL), first + 2000000);
  EXPECT_FALSE(c.producer_reset);
  c.stamp(100, 10102000000LL);
  auto reset = c.stamp(10, 10104000000LL);
  EXPECT_TRUE(c.producer_reset);
  EXPECT_EQ(reset, 10104000000LL);
  EXPECT_GE(c.stamp(12, 1000000000LL), reset);
}
TEST(TickClock, CachedQuantile) {
  TickClock c;
  EXPECT_EQ(c.stamp(0, 10000000000LL), 10000000000LL);
  // A lower arrival offset only affects stamps when the 10 Hz update is due.
  EXPECT_EQ(c.stamp(20, 10010000000LL), 10020000000LL);
  EXPECT_EQ(c.stamp(120, 10110000000LL), 10110000000LL);
}
TEST(Conversion, ValidationAndCalibration) {
  EXPECT_FALSE(normalize({0, 0, 0, 0}));
  EXPECT_FALSE(normalize({NAN, 0, 0, 0}));
  auto q = normalize({2, 0, 0, 0});
  ASSERT_TRUE(q);
  EXPECT_EQ((*q)[0], 1);
  EXPECT_EQ(calibrate({2, 4, 8}, {1, 2, 3}, {2, 3, 4}), (Vec{2, 6, 20}));
}
TEST(Motion, PreviousVelocityGapAndReset) {
  MotionIntegrator m;
  EXPECT_TRUE(m.update(1000000000, 1, {1, 0, 0}, {0, 0, 0}));
  EXPECT_TRUE(m.update(1100000000, 2, {9, 0, 0}, {0, 0, 0}));
  EXPECT_NEAR(m.position[0], .1, 1e-12);
  EXPECT_FALSE(m.update(1200000000, 2, {1, 0, 0}, {0, 0, 0}));
  EXPECT_FALSE(m.update(1000000000, 3, {1, 0, 0}, {0, 0, 0}));
  EXPECT_FALSE(m.update(1200000000, 3, {NAN, 0, 0}, {0, 0, 0}));
  EXPECT_TRUE(m.update(2000000000, 3, {1, 0, 0}, {0, 0, 0}));
  EXPECT_NEAR(m.position[0], .1, 1e-12);
  m.reset_time();
  EXPECT_TRUE(m.update(1000000000, 0, {1, 0, 0}, {0, 0, 0}));
  EXPECT_NEAR(m.position[0], .1, 1e-12);
}
TEST(Motion, MidpointRotation) {
  MotionIntegrator m;
  m.update(0, 0, {1, 0, 0}, {0, 0, 1});
  m.update(100000000, 1, {1, 0, 0}, {0, 0, 1});
  EXPECT_NEAR(m.position[0], .1 * std::cos(.05), 1e-12);
  EXPECT_NEAR(m.position[1], .1 * std::sin(.05), 1e-12);
  EXPECT_NEAR(m.orientation[0], std::cos(.05), 1e-12);
  EXPECT_NEAR(m.orientation[3], std::sin(.05), 1e-12);
}
TEST(Config, RejectInvalidInputs) {
  EXPECT_THROW(parse_config({"bridge", "--monitor-imu-rate", "0"}),
               std::runtime_error);
  EXPECT_THROW(parse_config({"bridge", "--run-mode", "invalid"}),
               std::runtime_error);
  EXPECT_THROW(parse_config({"bridge", "--unknown", "value"}),
               std::runtime_error);
  EXPECT_THROW(parse_config({"bridge", "--dds-topic"}), std::runtime_error);
  EXPECT_THROW(parse_config({"bridge", "--raw-ros-topic", "/imu/data_raw"}),
               std::runtime_error);
}
