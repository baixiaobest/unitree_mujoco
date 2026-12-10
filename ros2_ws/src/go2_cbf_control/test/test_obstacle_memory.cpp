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

TEST(ObstacleMemory, ClearingNeedsThreePhysicalScansAndMatchingHeight) {
  ObstacleMemory memory;
  memory.observe(1, 0, 0.5, 0, 0, 0);
  for (int i = 0; i < 4; ++i) {
    memory.begin_scan();
    memory.observe_free_ray(0, 0, 0, 2, 0, 0);  // passes below the return
    memory.end_scan();
  }
  ASSERT_EQ(memory.points().size(), 1u);
  for (int i = 0; i < 3; ++i) {
    memory.begin_scan();
    memory.observe_free_ray(0, 0, 0.5, 2, 0, 0.5);
    memory.observe_free_ray(0, 0, 0.5, 2, 0, 0.5);  // one vote per scan
    memory.end_scan();
    EXPECT_EQ(memory.points().size(), i == 2 ? 0u : 1u);
  }
}

TEST(ObstacleMemory, ClearThresholdIsConfigurable) {
  ObstacleMemory memory(0.1, 2.0, 3.0, 100, 2);
  memory.observe(1, 0, 0.5, 0, 0, 0);
  for (int i = 0; i < 2; ++i) {
    memory.begin_scan();
    memory.observe_free_ray(0, 0, 0.5, 2, 0, 0.5);
    memory.end_scan();
  }
  EXPECT_TRUE(memory.points().empty());
}

TEST(ObstacleMemory, ReturnOverridesFreeEvidence) {
  ObstacleMemory memory;
  memory.observe(1, 0, 0.5, 0, 0, 0);
  for (int i = 0; i < 4; ++i) {
    memory.begin_scan();
    memory.observe_free_ray(0, 0, 0.5, 2, 0, 0.5);
    memory.observe(1, 0, 0.5, i, 0, 0);
    memory.end_scan();
  }
  EXPECT_EQ(memory.points().size(), 1u);
}

TEST(ObstacleMemory, ClearingRequiresEvidenceAtAllObservedHeights) {
  ObstacleMemory memory;
  memory.observe(1, 0, 0.2, 0, 0, 0);
  memory.observe(1, 0, 0.8, 0, 0, 0);
  for (int i = 0; i < 4; ++i) {
    memory.begin_scan();
    memory.observe_free_ray(0, 0, 0.2, 2, 0, 0.2);
    memory.end_scan();
  }
  ASSERT_EQ(memory.points().size(), 1u);
  for (int i = 0; i < 3; ++i) {
    memory.begin_scan();
    memory.observe_free_ray(0, 0, 0.2, 2, 0, 0.2);
    memory.observe_free_ray(0, 0, 0.8, 2, 0, 0.8);
    memory.end_scan();
  }
  EXPECT_TRUE(memory.points().empty());
}

TEST(ObstacleMemory, UntrackedHeightSupportDisablesEarlyClearing) {
  ObstacleMemory memory;
  for (int i = 0; i < 5; ++i) memory.observe(1, 0, i * 0.2, 0, 0, 0);
  ASSERT_EQ(memory.points().size(), 1u);
  ASSERT_TRUE(memory.points()[0].support_overflow);
  for (int scan = 0; scan < 4; ++scan) {
    memory.begin_scan();
    for (int i = 0; i < 5; ++i) memory.observe_free_ray(0, 0, i * 0.2, 2, 0, i * 0.2);
    memory.end_scan();
  }
  EXPECT_EQ(memory.points().size(), 1u);
  memory.prune(4, 0, 0);
  EXPECT_TRUE(memory.points().empty());
}

TEST(ObstacleMemory, SameHeightReturnsAtDifferentPositionsRequireSeparateEvidence) {
  for (const bool separate_scans : {false, true}) {
    ObstacleMemory memory;
    memory.observe(1.01, 0.01, 0.2, 0, 0, 0);
    if (separate_scans) { memory.end_scan(); memory.begin_scan(); }
    memory.observe(1.09, 0.09, 0.2, 1, 0, 0);
    ASSERT_EQ(memory.points().size(), 1u);
    ASSERT_EQ(memory.points()[0].support_count, 2u);
    for (int scan = 0; scan < 3; ++scan) {
      memory.begin_scan();
      memory.observe_free_ray(0, .01, .2, 2, .01, .2);
      memory.end_scan();
    }
    ASSERT_EQ(memory.points().size(), 1u);
    for (int scan = 0; scan < 3; ++scan) {
      memory.begin_scan();
      memory.observe_free_ray(0, .01, .2, 2, .01, .2);
      memory.observe_free_ray(0, .09, .2, 2, .09, .2);
      memory.end_scan();
    }
    EXPECT_TRUE(memory.points().empty());
  }
}

TEST(ObstacleMemory, SpatialSupportOverflowRetainsCellUntilExpiry) {
  ObstacleMemory memory;
  for (const auto & xy : {std::array<double, 2>{1.01, .01}, {1.05, .01}, {1.09, .01},
                          {1.01, .05}, {1.09, .09}}) {
    memory.observe(xy[0], xy[1], .2, 0, 0, 0);
  }
  ASSERT_EQ(memory.points().size(), 1u);
  ASSERT_TRUE(memory.points()[0].support_overflow);
  for (int scan = 0; scan < 3; ++scan) {
    memory.begin_scan();
    for (double y : {.01, .05, .09}) memory.observe_free_ray(0, y, .2, 2, y, .2);
    memory.end_scan();
  }
  EXPECT_EQ(memory.points().size(), 1u);
  memory.prune(4., 0, 0);
  EXPECT_TRUE(memory.points().empty());
}

TEST(ObstacleMemory, MergedSupportUsesConservativeClearingTolerance) {
  ObstacleMemory memory;
  memory.observe(1.01, .05, .2, 0, 0, 0);
  memory.observe(1.01, .062, .2, 0, 0, 0);
  ASSERT_EQ(memory.points()[0].support_count, 1u);
  for (int scan = 0; scan < 3; ++scan) {
    memory.begin_scan();
    memory.observe_free_ray(0, .03, .2, 2, .03, .2);
    memory.end_scan();
  }
  EXPECT_EQ(memory.points().size(), 1u);
}
