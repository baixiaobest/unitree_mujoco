#include <gtest/gtest.h>
#include "go2_cbf_control/footprint_qp.hpp"
#include "go2_cbf_control/footprint_control.hpp"

using namespace go2_cbf_control;

TEST(FootprintQp, BypassesForFeasibleNominalAndPrunesRedundantRows) {
  FootprintSolverPool pool(0.05, 0.05, {1, 1, 1});
  const std::array<double, 3> lo{-1, -1, -1}, hi{1, 1, 1};
  const FootprintBarrier b{{1, 0, 0}, 2};
  const auto result = pool.solve(&b, 1, {2, 0, 0}, lo, hi, 1000);
  ASSERT_TRUE(result.accepted);
  EXPECT_FALSE(result.called);
  EXPECT_EQ(result.retained_count, 0);
  EXPECT_DOUBLE_EQ(result.u[0], 1);
}

TEST(FootprintQp, FindsBoundedSolutionAndEnforcesSlackLimit) {
  FootprintSolverPool pool(0.05, 0.05, {1, 1, 1});
  const std::array<double, 3> lo{-1, -1, -1}, hi{1, 1, 1};
  const FootprintBarrier b{{1, 0, 0}, -0.5};
  const auto result = pool.solve(&b, 1, {0, 0, 0}, lo, hi, 1000);
  ASSERT_TRUE(result.accepted) << result.reason;
  EXPECT_TRUE(result.called);
  EXPECT_GE(result.u[0] + result.slack[0], 0.5 - 1e-3);
  EXPECT_LE(result.slack[0], 0.05 + 1e-3);
}

TEST(FootprintQp, RejectsEmptyBoxAndInfeasibleConstraints) {
  FootprintSolverPool pool(0, 0.05, {1, 1, 1});
  const FootprintBarrier b{{1, 0, 0}, -2};
  EXPECT_FALSE(pool.solve(&b, 1, {0,0,0}, {1,0,0}, {0,1,1}, 1000).accepted);
  EXPECT_FALSE(pool.solve(&b, 1, {0,0,0}, {-1,-1,-1}, {1,1,1}, 1000).accepted);
}

TEST(FootprintQp, PruningAndWorkspaceSwitchingMatchFullProblem) {
  FootprintSolverPool pool(0.1, 0.1, {1, 1, 2});
  FootprintWorkspace full(64, 0.1, 0.1, {1, 1, 2});
  const std::array<double, 3> lo{-1, -1, -1}, hi{1, 1, 1};
  std::array<FootprintBarrier, 48> rows;
  std::array<int, 48> indices;
  for (int i = 0; i < 48; ++i) indices[i] = i;
  for (int active : {3, 20, 40, 4}) {
    for (int i = 0; i < 48; ++i) {
      const double angle = 6.283185307179586 * i / 48;
      rows[i] = {{std::cos(angle), std::sin(angle), 0.1 * std::cos(2 * angle)},
                 i < active ? 0.6 : 3.0};
    }
    const std::array<double, 3> nominal{0.9, 0.4, 0.1};
    const auto reduced = pool.solve(rows.data(), 48, nominal, lo, hi, 1000, true);
    const auto baseline = full.solve(rows.data(), indices.data(), 48, 48, nominal, lo, hi,
                                     1000, {0,0,0}, true);
    ASSERT_TRUE(reduced.accepted) << reduced.reason;
    ASSERT_TRUE(baseline.accepted) << baseline.reason;
    EXPECT_EQ(reduced.retained_count, active);
    for (int i = 0; i < 3; ++i) EXPECT_NEAR(reduced.u[i], baseline.u[i], 3e-3);
  }
}

TEST(FootprintQp, SlackTradeoffAndBoundsAreRespected) {
  FootprintSolverPool pool(0.5, 0.1, {1, 1, 1});
  const FootprintBarrier b{{1, 0, 0}, -0.5};
  const auto result = pool.solve(&b, 1, {0, 0, 0}, {-1,-1,-1}, {1,1,1}, 0.2);
  ASSERT_TRUE(result.accepted) << result.reason;
  EXPECT_NEAR(result.u[0], 0.1, 3e-3);
  EXPECT_NEAR(result.slack[0], 0.4, 3e-3);
}

TEST(FootprintQp, PrunedRowsKeepOriginalSlackNormalization) {
  FootprintSolverPool pool(0.5, 0.1, {1, 1, 1});
  std::array<FootprintBarrier, 10> rows;
  rows[0] = {{1, 0, 0}, -0.5};
  for (int i = 1; i < 10; ++i) rows[i] = {{1, 0, 0}, 2.0};
  const auto result = pool.solve(rows.data(), rows.size(), {0,0,0}, {-1,-1,-1}, {1,1,1}, 1.0);
  ASSERT_TRUE(result.accepted) << result.reason;
  EXPECT_EQ(result.retained_count, 1);
  EXPECT_NEAR(result.u[0], 0.05, 3e-3);
  EXPECT_NEAR(result.slack[0], 0.45, 3e-3);
}

TEST(FootprintQp, KeepsNearBoundaryRowsAndRejectsNonfiniteData) {
  FootprintSolverPool pool(0, 0.1, {1, 1, 1});
  const std::array<double, 3> lo{-1, -1, -1}, hi{1, 1, 1};
  const FootprintBarrier boundary{{1, 0, 0}, 1.0 + 5e-9};
  const auto result = pool.solve(&boundary, 1, {-1,0,0}, lo, hi, 1000);
  EXPECT_TRUE(result.accepted);
  EXPECT_EQ(result.retained_count, 1);
  EXPECT_TRUE(result.retained[0]);
  const FootprintBarrier invalid{{NAN, 0, 0}, 1};
  EXPECT_FALSE(pool.solve(&invalid, 1, {0,0,0}, lo, hi, 1000).accepted);
  EXPECT_FALSE(pool.solve(&boundary, 1, {NAN,0,0}, lo, hi, 1000).accepted);
  const FootprintBarrier overflow{{1e308, 1e308, 0}, 1e308};
  const auto invalid_evaluation = pool.solve(&overflow, 1, {1,1,0}, lo, hi, 1000);
  EXPECT_FALSE(invalid_evaluation.accepted);
  EXPECT_STREQ(invalid_evaluation.reason, "nonfinite_barrier_evaluation");
  const auto invalid_penalty = pool.solve(&boundary, 1, {0,0,0}, lo, hi, INFINITY);
  EXPECT_FALSE(invalid_penalty.accepted);
  EXPECT_STREQ(invalid_penalty.reason, "invalid_slack_penalty");
}

TEST(FootprintQp, MaximumWorkspaceSupportsAllPairConstraints) {
  FootprintSolverPool pool(0, 0.1, {1, 1, 1});
  std::array<FootprintBarrier, kMaxFootprintConstraints> rows;
  for (auto & row : rows) row = {{1, 0, 0}, -0.2};
  const auto result = pool.solve(rows.data(), rows.size(), {0,0,0}, {-1,-1,-1}, {1,1,1}, 1000);
  ASSERT_TRUE(result.accepted) << result.reason;
  EXPECT_EQ(result.original_count, kMaxFootprintConstraints);
  EXPECT_EQ(result.retained_count, kMaxFootprintConstraints);
  EXPECT_EQ(result.capacity, kMaxFootprintConstraints);
  EXPECT_GE(result.u[0], 0.2 - 1e-3);
}

TEST(FootprintControl, VelocityConversionAndYawCommandSlewAreEnforced) {
  Config config;
  config.tracking_tau_s = 0.3; config.accel_limit_x = config.accel_limit_y = 2;
  config.velocity_limit_x = config.velocity_limit_y = 1.5;
  config.max_yaw_rate_radps = 2; config.max_yaw_accel_radps2 = 3;
  config.slack_penalty = 1000; config.gamma1 = config.gamma2 = 2;
  FootprintSolverPool pool(0, 0.05, {1,1,1});
  std::array<Point, kMaxTotalPoints> obstacles{};
  std::vector<FootprintPoint> points(4);
  FootprintControlInput input;
  input.step_s = 0.02; input.yaw_tracking_tau = 0.3;
  input.obstacles = &obstacles; input.footprint = &points;
  input.target_x = 0.1; input.target_y = -0.05; input.target_yaw = 1;
  auto result = run_footprint_control(pool, config, input);
  ASSERT_TRUE(result.solver.accepted) << result.solver.reason;
  EXPECT_NEAR(result.command[0], input.target_x, 1e-12);
  EXPECT_NEAR(result.command[1], input.target_y, 1e-12);
  EXPECT_LE(result.command[2], 0.06 + 1e-12);
  input.step_s = 0;
  EXPECT_FALSE(run_footprint_control(pool, config, input).solver.accepted);
}

TEST(FootprintControl, OutOfRangeMeasuredYawRejectsEmptySlewEnvelope) {
  Config config;
  config.tracking_tau_s = 0.3; config.accel_limit_x = config.accel_limit_y = 2;
  config.velocity_limit_x = config.velocity_limit_y = 1.5;
  config.max_yaw_rate_radps = 2; config.max_yaw_accel_radps2 = 3;
  config.slack_penalty = 1000; config.gamma1 = config.gamma2 = 2;
  FootprintSolverPool pool(0, 0.05, {1,1,1});
  std::array<Point, kMaxTotalPoints> obstacles{};
  std::vector<FootprintPoint> points(4);
  FootprintControlInput input;
  input.step_s = 0.02; input.yaw_tracking_tau = 0.3;
  input.obstacles = &obstacles; input.footprint = &points;
  input.yaw_rate = 10.0;
  const auto result = run_footprint_control(pool, config, input);
  EXPECT_FALSE(result.solver.accepted);
  EXPECT_STREQ(result.solver.reason, "invalid_control_box");
}

TEST(FootprintControl, PlanarTrackingSimulationBrakesBeforeStaticObstacle) {
  Config config;
  config.tracking_tau_s = 0.3; config.accel_limit_x = config.accel_limit_y = 1.5;
  config.velocity_limit_x = config.velocity_limit_y = 1.5;
  config.max_yaw_rate_radps = 2; config.max_yaw_accel_radps2 = 3;
  config.slack_penalty = 1000; config.gamma1 = config.gamma2 = 2;
  FootprintSolverPool pool(0, 0.1, {1,1,1});
  std::array<Point, kMaxTotalPoints> obstacles{};
  const std::vector<FootprintPoint> footprint{
    {0.22, 0.14, 0.27}, {0.22, -0.14, 0.27},
    {-0.22, 0.14, 0.27}, {-0.22, -0.14, 0.27}};
  FootprintControlInput input;
  input.step_s = 0.02; input.yaw_tracking_tau = 0.3; input.margin = 0.1;
  input.target_x = 0.4; input.obstacles = &obstacles; input.obstacle_count = 1;
  input.footprint = &footprint;
  double x = 0, vx = 0, closest = 1e9;
  for (int tick = 0; tick < 300; ++tick) {
    obstacles[0].x = 1.5 - x; obstacles[0].y = 0;
    input.measured_x = vx;
    auto result = run_footprint_control(pool, config, input);
    ASSERT_TRUE(result.solver.accepted) << "tick " << tick << ": " << result.solver.reason;
    for (const auto & point : footprint)
      closest = std::min(closest, std::hypot(obstacles[0].x - point.x, point.y) - point.radius - input.margin);
    const double next_vx = vx + (1 - std::exp(-input.step_s / config.tracking_tau_s)) * (result.command[0] - vx);
    x += 0.5 * (vx + next_vx) * input.step_s;
    vx = next_vx;
  }
  EXPECT_GE(closest, -0.01);
  EXPECT_LT(vx, 0.05);
}

// Independent analytic oracle: duplicate rows must not change the normalized
// L1 slack objective, even when a different pool capacity is selected.
TEST(FootprintQp, EveryCapacityBoundaryMatchesWeightedSoftProjection) {
  const std::array<double, 3> weights{1.0, 2.0, 4.0};
  FootprintSolverPool pool(2.0, 0.1, weights);
  const std::array<double, 3> lo{-2,-2,-2}, hi{2,2,2};
  std::array<FootprintBarrier, kMaxFootprintConstraints> rows;
  const std::array<int, 17> counts{1,8,9,16,17,32,33,64,65,128,129,256,257,320,9,1,320};
  for (int n : counts) {
    // Change row identities and signs as well as capacity. Stale slacks/duals
    // from a previous solve must not influence the new mathematical problem.
    const double sign = n % 2 ? -1.0 : 1.0;
    const std::array<double, 3> a{sign, 0.5, -0.25};
    for (int i = 0; i < n; ++i) rows[i] = {a, -1.0};
    const double penalty = 0.4;
    const auto result = pool.solve(rows.data(), n, {0,0,0}, lo, hi, penalty);
    ASSERT_TRUE(result.accepted) << "count=" << n << " reason=" << result.reason;
    ASSERT_TRUE(result.called);
    int expected_capacity = 320;
    for (int capacity : {8,16,32,64,128,256,320}) {
      if (capacity >= n) { expected_capacity = capacity; break; }
    }
    EXPECT_EQ(result.capacity, expected_capacity);
    double expected_slack = 1.0;
    for (int k = 0; k < 3; ++k) {
      const double expected = penalty * a[k] / (2 * weights[k]);
      EXPECT_NEAR(result.u[k], expected, 3e-3) << "count=" << n << " axis=" << k;
      expected_slack -= a[k] * expected;
    }
    for (int i = 0; i < n; ++i)
      EXPECT_NEAR(result.slack[i], expected_slack, 3e-3) << "count=" << n;
  }
}

TEST(FootprintControl, TransparentConversionWithIndependentAngularTimeConstant) {
  Config config;
  config.tracking_tau_s = 0.15;
  config.accel_limit_x = config.accel_limit_y = 2;
  config.velocity_limit_x = config.velocity_limit_y = 1.5;
  config.max_yaw_rate_radps = 2; config.max_yaw_accel_radps2 = 3;
  config.slack_penalty = 1000;
  FootprintSolverPool pool(0, 0.1, {1,1,1});
  std::array<Point, kMaxTotalPoints> obstacles{};
  std::vector<FootprintPoint> points(4);
  FootprintControlInput in;
  in.step_s = 0.02; in.yaw_tracking_tau = 0.7;
  in.obstacles = &obstacles; in.footprint = &points;
  in.measured_x = 0.2; in.measured_y = -0.1;
  in.yaw_rate = in.previous_yaw_command = 0.4;
  in.target_x = 0.25; in.target_y = -0.13; in.target_yaw = 0.43;
  const auto out = run_footprint_control(pool, config, in);
  ASSERT_TRUE(out.solver.accepted) << out.solver.reason;
  EXPECT_FALSE(out.solver.called);
  EXPECT_NEAR(out.command[0], in.target_x, 1e-12);
  EXPECT_NEAR(out.command[1], in.target_y, 1e-12);
  EXPECT_NEAR(out.command[2], in.target_yaw, 1e-12);
}
