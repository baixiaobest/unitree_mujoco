#include <gtest/gtest.h>
#include <random>
#include "go2_cbf_control/cbf_qp.hpp"
using namespace go2_cbf_control;

Config configuration() {
  Config c{}; c.max_lidar_points=64; c.gamma1=c.gamma2=2.;
  c.slack_penalty=1000.; c.max_cbf_slack=.5; c.solver_time_limit_s=.1;
  return c;
}
TEST(WorldQp, RotatedBodyBoundsAndBarriersMatchIndependentBodyProblem) {
  auto config=configuration();
  StaticCbfQp body(config, 1e-7, 10000),world(config, 1e-7, 10000);
  std::mt19937 gen(20261006); std::uniform_real_distribution<double> angles(-3.14,3.14);
  for(int iteration=0;iteration<200;++iteration) {
    const double yaw=angles(gen),c=std::cos(yaw),s=std::sin(yaw);
    std::array<Point,kMaxPoints> pb{},pw{};
    for(int i=0;i<4;++i) {
      double a=angles(gen),r=1.1+.15*i;
      pb[i]={r*std::cos(a),r*std::sin(a),r,false};
      pw[i]={c*pb[i].x-s*pb[i].y,s*pb[i].x+c*pb[i].y,r,false};
    }
    const double nx=.8,ny=-.3,vx=.2,vy=-.1;
    auto b=body.solve(nx,ny,pb,4,vx,vy,.7,-1.3,-.7,1.1,.9);
    auto w=world.solve(c*nx-s*ny,s*nx+c*ny,pw,4,c*vx-s*vy,s*vx+c*vy,.7,-1.3,-.7,1.1,.9,yaw);
    ASSERT_TRUE(b.solved); ASSERT_TRUE(w.solved);
    EXPECT_NEAR(b.u_x,c*w.u_x+s*w.u_y,5e-3);
    EXPECT_NEAR(b.u_y,-s*w.u_x+c*w.u_y,5e-3);
    EXPECT_LE(w.max_constraint_violation,1e-3);
  }
}
TEST(WorldQp, DynamicWorldCoordinatesMatchBodyCoordinatesAfterTranslationAndTurn) {
  auto config = configuration();
  CbfQp body(config, 1e-7, 10000), world(config, 1e-7, 10000);
  const double yaw = 0.83, c = std::cos(yaw), s = std::sin(yaw);
  const double robot_x = 7.2, robot_y = -3.4;
  const double obstacle_world_x = robot_x + c * 1.1 - s * 0.3;
  const double obstacle_world_y = robot_y + s * 1.1 + c * 0.3;
  const double obstacle_body_vx = -0.35, obstacle_body_vy = 0.12;
  std::array<Point, kMaxPoints> body_points{}, world_points{};
  body_points[0] = {1.1, 0.3, std::hypot(1.1, 0.3), false, obstacle_body_vx, obstacle_body_vy};
  world_points[0] = {
    obstacle_world_x - robot_x, obstacle_world_y - robot_y, std::hypot(1.1, 0.3), false,
    c * obstacle_body_vx - s * obstacle_body_vy,
    s * obstacle_body_vx + c * obstacle_body_vy};
  const double measured_body_x = 0.21, measured_body_y = -0.08;
  const double nominal_body_x = 0.1, nominal_body_y = 0.05;
  auto b = body.solve(nominal_body_x, nominal_body_y, body_points, 1,
    measured_body_x, measured_body_y, 0.7, -2, -2, 2, 2);
  auto w = world.solve(c * nominal_body_x - s * nominal_body_y,
    s * nominal_body_x + c * nominal_body_y, world_points, 1,
    c * measured_body_x - s * measured_body_y, s * measured_body_x + c * measured_body_y,
    0.7, -2, -2, 2, 2, yaw);
  ASSERT_TRUE(b.solved); ASSERT_TRUE(w.solved);
  EXPECT_NEAR(b.u_x, c * w.u_x + s * w.u_y, 5e-3);
  EXPECT_NEAR(b.u_y, -s * w.u_x + c * w.u_y, 5e-3);
  EXPECT_LE(w.max_constraint_violation, 1e-3);
}
TEST(WorldQp, EmptyPointsStillRespectRotatedAsymmetricEnvelope) {
  auto config=configuration(); StaticCbfQp qp(config); std::array<Point,kMaxPoints> p{};
  auto r=qp.solve(5,5,p,0,0,0,.7,-.2,-.4,.3,.6,1.5707963267948966);
  ASSERT_TRUE(r.solved);
  EXPECT_NEAR(r.u_x,.4,1e-3); EXPECT_NEAR(r.u_y,.3,1e-3);
  EXPECT_LE(r.max_constraint_violation,1e-3);
}
TEST(WorldQp, ApproachingObstacleChangesAccelerationWhileZeroVelocityRetainsStaticResult) {
  auto config = configuration();
  CbfQp qp(config, 1e-7, 10000);
  std::array<Point, kMaxPoints> points{};
  points[0] = {1.0, 0.0, 1.0, false};
  const auto static_result = qp.solve(0.0, 0.0, points, 1, 0.0, 0.0, 0.7, -5, -5, 5, 5);
  ASSERT_TRUE(static_result.solved);
  EXPECT_NEAR(static_result.u_x, 0.0, 1e-4);
  points[0].velocity_x = -0.5;
  const auto dynamic_result = qp.solve(0.0, 0.0, points, 1, 0.0, 0.0, 0.7, -5, -5, 5, 5);
  ASSERT_TRUE(dynamic_result.solved);
  EXPECT_NEAR(dynamic_result.u_x, -0.73, 1e-3);
  EXPECT_LE(dynamic_result.max_constraint_violation, 1e-3);
}
TEST(WorldQp, SlackAndInfeasibility) {
  auto config=configuration(); StaticCbfQp qp(config); std::array<Point,kMaxPoints> p{};
  p[0]={.69,0,.69,false};
  auto r=qp.solve(0,0,p,1,0,0,.7,0,0,0,0);
  ASSERT_TRUE(r.solved); EXPECT_GT(r.max_slack,0.); EXPECT_LE(r.max_constraint_violation,1e-3);
  p[0]={.1,0,.1,false};
  r=qp.solve(0,0,p,1,0,0,.7,0,0,0,0);
  EXPECT_FALSE(r.solved);
}
TEST(WorldQp, FiniteTimeLimitedInfeasibleCandidateIsRejected) {
  SolverResult r{}; r.has_candidate=true; r.timed_out_or_iter_limit=true;
  r.max_constraint_violation=.01;
  EXPECT_STREQ(validate_candidate(r,1,.5),"constraint_violation");
  r.max_constraint_violation=0.; EXPECT_EQ(validate_candidate(r,1,.5),nullptr);
  r.slack[0]=.6; EXPECT_STREQ(validate_candidate(r,1,.5),"slack_limit_exceeded");
  r.slack[0]=std::numeric_limits<double>::quiet_NaN();
  EXPECT_STREQ(validate_candidate(r,1,.5),"nonfinite_slack");
}

TEST(WorldQp, AdditionalMemoryRowsConstrainTheSolution) {
  auto config = configuration();
  config.max_cbf_slack = 0.5;
  config.solver_time_limit_s = 1.0;
  MemoryCbfQp qp(config, 1e-5, 30000);
  std::array<Point, kMaxTotalPoints> points{};
  for (int i = 0; i < kMaxPoints; ++i) points[i] = {2.0, 0.0, 2.0, false};
  points[64] = {1.0, 0.0, 1.0, true};
  const auto result = qp.solve(1.0, 0.0, points, 65, 0.5, 0.0, 0.7, -5, -5, 5, 5);
  ASSERT_TRUE(result.solved) << result.status_text << " violation=" << result.max_constraint_violation;
  EXPECT_LT(result.u_x, -0.65);
  EXPECT_LE(result.max_constraint_violation, 1e-3);
}

TEST(WorldQp, EnlargedWorkspaceAgreesWithOriginalWhenNoMemoryIsSelected) {
  auto config = configuration();
  config.solver_time_limit_s = 1.0;
  CbfQp original(config, 1e-5, 30000);
  MemoryCbfQp expanded(config, 1e-5, 30000);
  std::array<Point, kMaxTotalPoints> points{};
  points[0] = {1., 0., 1., false};
  points[1] = {0., 1.2, 1.2, false};
  const auto a = original.solve(0.4, 0.3, points, 2, 0.5, 0., 0.7, -5, -5, 5, 5);
  const auto b = expanded.solve(0.4, 0.3, points, 2, 0.5, 0., 0.7, -5, -5, 5, 5);
  ASSERT_TRUE(a.solved) << a.status_text;
  ASSERT_TRUE(b.solved) << b.status_text;
  EXPECT_NEAR(a.u_x, b.u_x, 1e-3);
  EXPECT_NEAR(a.u_y, b.u_y, 1e-3);
}

TEST(WorldQp, MemoryCellInflationMakesBarrierMoreConservative) {
  auto config = configuration();
  config.solver_time_limit_s = 1.0;
  MemoryCbfQp qp(config, 1e-5, 30000);
  std::array<Point, kMaxTotalPoints> points{};
  points[0] = {1.0, 0.0, 1.0, true};
  const auto normal = qp.solve(0.5, 0.0, points, 1, 0.3, 0., 0.7, -5, -5, 5, 5);
  points[0].margin_adjustment = 0.14;
  const auto inflated = qp.solve(0.5, 0.0, points, 1, 0.3, 0., 0.7, -5, -5, 5, 5);
  ASSERT_TRUE(normal.solved);
  ASSERT_TRUE(inflated.solved);
  EXPECT_LT(inflated.u_x, normal.u_x);
}

TEST(WorldQp, ExtraRowsPreserveExistingSlackPenaltyNormalization) {
  auto config = configuration();
  config.solver_time_limit_s = 1.0;
  config.slack_penalty = 0.02;
  CbfQp original(config, 1e-7, 30000);
  MemoryCbfQp expanded(config, 1e-7, 30000);
  std::array<Point, kMaxTotalPoints> points{};
  points[0] = {.69, 0., .69, false};
  points[1] = {2., 0., 2., true};
  const auto a = original.solve(0., 0., points, 1, 0., 0., .7, -5, -5, 5, 5);
  const auto b = expanded.solve(0., 0., points, 2, 0., 0., .7, -5, -5, 5, 5, 0., 1);
  ASSERT_TRUE(a.solved) << a.status_text;
  ASSERT_TRUE(b.solved) << b.status_text;
  EXPECT_NEAR(a.u_x, b.u_x, 1e-4);
  EXPECT_NEAR(a.slack[0], b.slack[0], 1e-4);
}

// Independent analytic projection onto a half-plane with inactive box limits.
TEST(WorldQp, MatchesAnalyticBarrierProjection) {
  auto config=configuration(); StaticCbfQp qp(config,1e-7,10000);
  std::array<Point,kMaxPoints> points{};
  for(int i=0;i<72;++i) {
    double a=i*3.141592653589793/36, x=std::cos(a),y=std::sin(a);
    points[0]={x,y,1,false};
    // At v=.5 toward the point, offset=.5-4+2.04=-1.46.
    // Constraint -2*[x,y].u >= 1.46 => nearest nominal (.2*[x,y]) is -.73*[x,y].
    auto r=qp.solve(.2*x,.2*y,points,1,.5*x,.5*y,.7,-5,-5,5,5,a+.31);
    ASSERT_TRUE(r.solved);
    EXPECT_NEAR(r.u_x,-.73*x,1e-5); EXPECT_NEAR(r.u_y,-.73*y,1e-5);
    EXPECT_LE(r.max_slack,1e-5);
  }
}
