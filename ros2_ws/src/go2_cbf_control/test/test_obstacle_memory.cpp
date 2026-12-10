#include <gtest/gtest.h>
#include "go2_cbf_control/obstacle_memory.hpp"

using go2_cbf_control::ObstacleMemory;

TEST(ObstacleMemory, RefreshAndExpiry) {
  ObstacleMemory memory;
  memory.observe(-0.21, 0.01, 0.2, 1.0, 0, 0);
  memory.begin_scan();
  memory.observe(-0.22, 0.02, 0.3, 2.0, 0, 0);
  ASSERT_EQ(memory.points().size(), 1u);
  EXPECT_DOUBLE_EQ(memory.points()[0].z, 0.3);
  memory.prune(5.0, 0, 0);
  EXPECT_EQ(memory.points().size(), 1u);
  memory.prune(5.01, 0, 0);
  EXPECT_TRUE(memory.points().empty());
}

TEST(ObstacleMemory, RearSectorCoverageAndRotation) {
  ObstacleMemory memory;
  memory.observe(-1.0, 0.0, 0.2, 0.0, 0, 0);
  memory.observe(-1.2, 0.01, 0.2, 0.0, 0, 0);
  memory.observe(-0.5, 0.8, 0.2, 0.0, 0, 0);
  memory.observe(0.5, 0.0, 0.2, 0.0, 0, 0);
  const auto selected = memory.select_rear(0, 0, 0, 2);
  ASSERT_EQ(selected.size(), 2u);
  EXPECT_EQ(selected[0], 2u);
  EXPECT_EQ(selected[1], 0u);
  const auto turned = memory.select_rear(0, 0, 3.141592653589793, 16);
  ASSERT_EQ(turned.size(), 1u);
  EXPECT_EQ(turned[0], 3u);
}

TEST(ObstacleMemory, RadiusAndCapacityAreBounded) {
  ObstacleMemory memory(0.1, 2.0, 3.0, 1);
  memory.observe(3, 0, 0, 0, 0, 0);
  EXPECT_TRUE(memory.points().empty());
  memory.observe(1, 0, 0, 0, 0, 0);
  memory.observe(-1, 0, 0, 0, 0, 0);
  EXPECT_EQ(memory.points().size(), 1u);
  EXPECT_EQ(memory.cap_hits(), 1u);
  memory.prune(1, -2, 0);
  EXPECT_TRUE(memory.points().empty());
}

TEST(ObstacleMemory, FullMemoryProtectsDirectionalCoverage) {
  ObstacleMemory memory(0.1, 2.0, 3.0, 3);
  memory.observe(-0.5, 0.0, 0.2, 0, 0, 0);
  memory.observe(-1.5, 0.0, 0.2, 0, 0, 0);
  memory.observe(0.0, 0.5, 0.2, 0, 0, 0);
  memory.observe(0.0, -0.5, 0.2, 0, 0, 0);
  ASSERT_EQ(memory.points().size(), 3u);
  EXPECT_EQ(memory.evictions(), 1u);
  EXPECT_NEAR(memory.points()[1].y, -0.5, 1e-9);
}

TEST(ObstacleMemory, UnobservedCellRemainsUntilTimeout) {
  ObstacleMemory memory(0.1, 2.0, 3.0, 100);
  memory.observe(0.5, 0.0, 0.2, 1.0, 0.0, 0.0);
  for (int i = 0; i < 10; ++i) memory.begin_scan();
  memory.prune(4.0, 0.0, 0.0);
  EXPECT_EQ(memory.points().size(), 1u);
  memory.prune(4.01, 0.0, 0.0);
  EXPECT_TRUE(memory.points().empty());
  EXPECT_EQ(memory.expired(), 1u);
}

TEST(ObstacleMemory, FootprintClearsOnlyPointsInsideRotatedBody) {
  ObstacleMemory memory;
  memory.observe(0.0, 0.15, 0.2, 1.0, 0.0, 0.0);
  memory.observe(0.0, 0.25, 0.2, 1.0, 0.0, 0.0);
  memory.observe(0.1, 0.0, 0.2, 1.0, 0.0, 0.0);
  memory.clear_footprint(0.0, 0.0, 1.5707963267948966, 0.1881, 0.04675);
  ASSERT_EQ(memory.points().size(), 2u);
  EXPECT_EQ(memory.cleared(), 1u);
}

TEST(ObstacleMemory, NominalStanceClearsNearLegButKeepsOutsidePoints) {
  ObstacleMemory memory;
  memory.observe(0.19, 0.09, 0.2, 1.0, 0.0, 0.0);
  memory.observe(0.19, 0.16, 0.2, 1.0, 0.0, 0.0);
  memory.observe(0.25, 0.12, 0.2, 1.0, 0.0, 0.0);
  memory.clear_footprint(0.0, 0.0, 0.0, 0.22, 0.14);
  ASSERT_EQ(memory.points().size(), 2u);
  EXPECT_EQ(memory.cleared(), 1u);
}
