#include <gtest/gtest.h>

#include "go2_cbf_control/cbf_math.hpp"
#include "go2_cbf_control/footprint_cbf.hpp"

TEST(FootprintCbf, CenterPointReducesToExistingDynamicBarrier) {
  const auto b = go2_cbf_control::footprint_barrier(
    {0.0, 0.0, 0.4}, {1.2, -0.3}, {0.2, -0.1}, {0.5, 0.4},
    0.0, 0.1, 2.0, 3.0);
  EXPECT_DOUBLE_EQ(b.a[0], -2.4);
  EXPECT_DOUBLE_EQ(b.a[1], 0.6);
  EXPECT_DOUBLE_EQ(b.a[2], 0.0);
  EXPECT_NEAR(b.b, go2_cbf_control::dynamic_barrier_offset(
    -1.2, 0.3, 0.5, 0.4, 0.2, -0.1, 2.0, 3.0, 0.5), 1e-12);
}

TEST(FootprintCbf, BoxMinimumMatchesAllVertices) {
  const std::array<double, 3> lo{-2.0, -1.0, -0.5}, hi{1.0, 3.0, 0.8};
  for (const auto & a : {std::array<double, 3>{1, -2, 3},
                         std::array<double, 3>{-1, 0, -0.2}}) {
    const go2_cbf_control::FootprintBarrier b{a, 0.7};
    double expected = INFINITY;
    for (int mask = 0; mask < 8; ++mask) {
      double value = b.b;
      for (int i = 0; i < 3; ++i) value += a[i] * ((mask & (1 << i)) ? hi[i] : lo[i]);
      expected = std::min(expected, value);
    }
    EXPECT_NEAR(go2_cbf_control::minimum_over_box(b, lo, hi), expected, 1e-12);
  }
}

TEST(FootprintCbf, BarrierMatchesRigidBodyFiniteDifferences) {
  using go2_cbf_control::FootprintPoint;
  const FootprintPoint p{0.22, -0.14, 0.27};
  const std::array<double, 2> obstacle{0.8, -0.4}, obstacle_v{-0.2, 0.1};
  const std::array<double, 2> v{0.5, -0.3};
  const std::array<double, 3> u{0.7, -0.2, 0.9};
  const double omega = 0.8, g1 = 2, g2 = 3, radius = 0.27 + 0.1;
  const auto row = go2_cbf_control::footprint_barrier(p, obstacle, obstacle_v, v, omega, 0.1, g1, g2);
  const auto h = [&](double t) {
    const double theta = omega*t + 0.5*u[2]*t*t;
    const double px = v[0]*t + 0.5*(u[0] - omega*v[1])*t*t +
      std::cos(theta)*p.x - std::sin(theta)*p.y;
    const double py = v[1]*t + 0.5*(u[1] + omega*v[0])*t*t +
      std::sin(theta)*p.x + std::cos(theta)*p.y;
    const double rx = px - obstacle[0] - obstacle_v[0]*t;
    const double ry = py - obstacle[1] - obstacle_v[1]*t;
    return rx*rx + ry*ry - radius*radius;
  };
  const double dt = 1e-4, h0 = h(0), hp = h(dt), hm = h(-dt);
  const double numerical = (hp - 2*h0 + hm)/(dt*dt) +
    (g1+g2)*(hp-hm)/(2*dt) + g1*g2*h0;
  const double analytic = row.b + row.a[0]*u[0] + row.a[1]*u[1] + row.a[2]*u[2];
  EXPECT_NEAR(analytic, numerical, 1e-6);
}

TEST(FootprintCbf, WorldObstacleAndVelocityRotateIntoBodyFrame) {
  struct Point { double x, y, velocity_x, velocity_y, margin_adjustment; };
  const std::array<Point, 1> world{{{0.0, 1.0, 0.0, 0.3, 0.02}}};
  const std::array<go2_cbf_control::FootprintPoint, 1> footprint{{{0.2, 0.1, 0.27}}};
  std::array<go2_cbf_control::FootprintBarrier, 1> rows{};
  const int count = go2_cbf_control::build_footprint_barriers(world, 1, footprint,
    M_PI / 2, {0.5, 0.1}, 0.4, 0.3, 2, 2, rows);
  const auto expected = go2_cbf_control::footprint_barrier(footprint[0], {1, 0}, {0.3, 0},
    {0.5, 0.1}, 0.4, 0.32, 2, 2);
  ASSERT_EQ(count, 1);
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(rows[0].a[i], expected.a[i], 1e-12);
  EXPECT_NEAR(rows[0].b, expected.b, 1e-12);
}

TEST(CbfMath, ZohGainIsPositiveAndExceedsStep) {
  EXPECT_GT(go2_cbf_control::zoh_gain(0.02, 0.30), 0.02);
}

TEST(CbfMath, StaticBarrierMatchesReferenceExpression) {
  EXPECT_DOUBLE_EQ(
    go2_cbf_control::static_barrier_offset(-1.0, 0.0, 0.5, 0.0, 2.0, 2.0, 0.7),
    2.0 * 0.25 + 2.0 * 4.0 * -0.5 + 4.0 * (1.0 - 0.49));
}

TEST(CbfMath, ZeroObstacleVelocityMatchesStaticAndMovingVelocityUsesRelativeSpeed) {
  const double static_offset = go2_cbf_control::static_barrier_offset(-1.0, 0.2, 0.5, -0.1, 2.0, 2.0, 0.7);
  EXPECT_DOUBLE_EQ(
    go2_cbf_control::dynamic_barrier_offset(-1.0, 0.2, 0.5, -0.1, 0.0, 0.0, 2.0, 2.0, 0.7),
    static_offset);
  EXPECT_DOUBLE_EQ(
    go2_cbf_control::dynamic_barrier_offset(-1.0, 0.2, 0.5, -0.1, 0.3, 0.2, 2.0, 2.0, 0.7),
    go2_cbf_control::static_barrier_offset(-1.0, 0.2, 0.2, -0.3, 2.0, 2.0, 0.7));
}

TEST(CbfMath, ControlledStopNeverChangesSign) {
  EXPECT_DOUBLE_EQ(go2_cbf_control::approach_zero(0.01, 0.02), 0.0);
  EXPECT_DOUBLE_EQ(go2_cbf_control::approach_zero(-0.4, 0.1), -0.3);
}

TEST(CbfMath, PlanarTargetSlewLimitsVectorChangeWithoutDistortingDirection) {
  const auto first = go2_cbf_control::slew_planar_target(0.6, 0.8, 0.0, 0.0, 2.0, 0.02);
  EXPECT_NEAR(first[0], 0.024, 1e-12);
  EXPECT_NEAR(first[1], 0.032, 1e-12);
  EXPECT_NEAR(std::hypot(first[0], first[1]), 0.04, 1e-12);

  const auto small = go2_cbf_control::slew_planar_target(0.03, 0.02, 0.0, 0.0, 2.0, 0.02);
  EXPECT_DOUBLE_EQ(small[0], 0.03);
  EXPECT_DOUBLE_EQ(small[1], 0.02);
  const auto no_time = go2_cbf_control::slew_planar_target(1.0, 0.0, 0.0, 0.0, 2.0, 0.0);
  EXPECT_DOUBLE_EQ(no_time[0], 0.0);
}

TEST(CbfMath, PlanarTargetSlewReversesAndConvergesWithoutOvershoot) {
  double x = 0.4, y = 0.0;
  for (int tick = 0; tick < 20; ++tick) {
    const auto next = go2_cbf_control::slew_planar_target(-0.2, 0.0, x, y, 2.0, 0.02);
    EXPECT_LE(std::hypot(next[0] - x, next[1] - y), 0.04 + 1e-12);
    x = next[0]; y = next[1];
  }
  EXPECT_NEAR(x, -0.2, 1e-12);
  EXPECT_DOUBLE_EQ(y, 0.0);
}

TEST(CbfMath, DisabledNavigationSlewPassesPolicyReferenceUnchanged) {
  const auto target = go2_cbf_control::planar_policy_reference(
    false, 1.0, -0.5, 0.0, 0.0, 2.0, 0.02);
  EXPECT_DOUBLE_EQ(target[0], 1.0);
  EXPECT_DOUBLE_EQ(target[1], -0.5);
  const auto enabled = go2_cbf_control::planar_policy_reference(
    true, 1.0, -0.5, 0.0, 0.0, 2.0, 0.02);
  EXPECT_NEAR(std::hypot(enabled[0], enabled[1]), 0.04, 1e-12);
}

TEST(CbfMath, VelocityDeadzoneGatesPlanarNormAndYawIndependently) {
  double x = 0.06, y = 0.07, wz = 0.2;
  go2_cbf_control::apply_velocity_deadzone(x, y, wz, 0.1, 0.1);
  EXPECT_DOUBLE_EQ(x, 0.0);
  EXPECT_DOUBLE_EQ(y, 0.0);
  EXPECT_DOUBLE_EQ(wz, 0.2);

  x = 0.08; y = 0.08; wz = -0.09;
  go2_cbf_control::apply_velocity_deadzone(x, y, wz, 0.1, 0.1);
  EXPECT_DOUBLE_EQ(x, 0.08);
  EXPECT_DOUBLE_EQ(y, 0.08);
  EXPECT_DOUBLE_EQ(wz, 0.0);

  x = 0.1; y = 0.0; wz = -0.1;
  go2_cbf_control::apply_velocity_deadzone(x, y, wz, 0.1, 0.1);
  EXPECT_DOUBLE_EQ(x, 0.1);
  EXPECT_DOUBLE_EQ(wz, -0.1);
}

TEST(CbfMath, YawGovernorLimitsRateAndAcceleration) {
  // At 50 Hz and 1 rad/s^2, a target may alter the command by 0.02 rad/s.
  EXPECT_DOUBLE_EQ(go2_cbf_control::limited_yaw_command(2.0, 0.0, 0.6, 1.0, 0.02), 0.02);
  EXPECT_DOUBLE_EQ(go2_cbf_control::limited_yaw_command(-2.0, 0.6, 0.6, 1.0, 0.02), 0.58);
  EXPECT_DOUBLE_EQ(go2_cbf_control::limited_yaw_command(2.0, 2.0, 0.6, 1.0, 0.02), 0.6);
}

TEST(CbfMath, YawGovernorAccumulatesThroughOutputDeadzone) {
  // At 50 Hz, each 3 rad/s^2 step is only 0.06 rad/s. Applying the
  // 0.10-rad/s deadzone to the governor state would prevent any turn.
  double governor_state = 0.0;
  double published_yaw = 0.0;
  for (int tick = 0; tick < 2; ++tick) {
    governor_state = go2_cbf_control::limited_yaw_command(1.0, governor_state, 2.0, 3.0, 0.02);
    published_yaw = governor_state;
    double x = 0.0, y = 0.0;
    go2_cbf_control::apply_velocity_deadzone(x, y, published_yaw, 0.1, 0.1);
    if (tick == 0) EXPECT_DOUBLE_EQ(published_yaw, 0.0);
  }
  EXPECT_NEAR(governor_state, 0.12, 1e-12);
  EXPECT_NEAR(published_yaw, 0.12, 1e-12);
}

TEST(CbfMath, TransientBadTicksHoldTheLastValidCommand) {
  constexpr double grace_s = 0.25;
  EXPECT_EQ(
    go2_cbf_control::fault_response(false, 0.0, grace_s),
    go2_cbf_control::FaultResponse::kHoldLastValidCommand);
  EXPECT_EQ(
    go2_cbf_control::fault_response(false, 0.24, grace_s),
    go2_cbf_control::FaultResponse::kHoldLastValidCommand);
  EXPECT_EQ(
    go2_cbf_control::fault_response(false, 0.25, grace_s),
    go2_cbf_control::FaultResponse::kSlewToStop);
}

TEST(CbfMath, OneHealthyTickImmediatelyCancelsControlledStop) {
  EXPECT_EQ(
    go2_cbf_control::fault_response(true, 100.0, 0.25),
    go2_cbf_control::FaultResponse::kUseCandidate);
}

TEST(FootprintCbf, IndependentWorldFrameOracleForPureAndCombinedMotion) {
  // Each tuple contains body vx, vy, omega, dvx/dt, dvy/dt, alpha.
  const std::array<std::array<double, 6>, 5> cases{{
    {0.4,-0.2,0,0,0,0}, {0,0,0.7,0,0,0},
    {0,0,0,0,0,0.9}, {0.2,0.1,0,0.3,-0.4,0},
    {0.4,-0.2,0.7,0.3,-0.4,0.9}}};
  for (double yaw : {-2.8, 0.0, 1.7}) for (const auto & state : cases) {
    const double c = std::cos(yaw), s = std::sin(yaw);
    const go2_cbf_control::FootprintPoint p{0.22,-0.14,0.27};
    const double ox = 0.8, oy = -0.5;
    const double bx = c*ox+s*oy, by = -s*ox+c*oy;
    const auto row = go2_cbf_control::footprint_barrier(p, {bx,by}, {0,0},
      {state[0],state[1]}, state[2], 0.1, 2, 3);
    // World trajectory uses physical acceleration, with the rotating-frame
    // correction included independently of the barrier implementation.
    const double vx = c*state[0]-s*state[1], vy = s*state[0]+c*state[1];
    const double axb = state[3]-state[2]*state[1];
    const double ayb = state[4]+state[2]*state[0];
    const double ax = c*axb-s*ayb, ay = s*axb+c*ayb;
    auto h = [&](double t) {
      const double angle = yaw+state[2]*t+0.5*state[5]*t*t;
      const double rx = vx*t+0.5*ax*t*t+std::cos(angle)*p.x-std::sin(angle)*p.y-ox;
      const double ry = vy*t+0.5*ay*t*t+std::sin(angle)*p.x+std::cos(angle)*p.y-oy;
      return rx*rx+ry*ry-0.37*0.37;
    };
    const double dt = 1e-4;
    const double numerical = (h(dt)-2*h(0)+h(-dt))/(dt*dt)+
      5*(h(dt)-h(-dt))/(2*dt)+6*h(0);
    EXPECT_NEAR(row.b+row.a[0]*state[3]+row.a[1]*state[4]+row.a[2]*state[5],
      numerical, 2e-6) << "yaw=" << yaw << " omega=" << state[2];
  }
}
