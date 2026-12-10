#pragma once

#include <array>
#include <chrono>
#include <cmath>
#include "go2_cbf_control/cbf_qp.hpp"
#include "go2_cbf_control/footprint_qp.hpp"

namespace go2_cbf_control {

struct FootprintControlInput {
  double step_s{}, yaw{}, yaw_rate{}, previous_yaw_command{};
  double measured_x{}, measured_y{}, target_x{}, target_y{}, target_yaw{};
  double margin{}, yaw_tracking_tau{};
  const std::array<Point, kMaxTotalPoints> * obstacles{};
  int obstacle_count{};
  const std::vector<FootprintPoint> * footprint{};
  bool trace_enabled{};
};

struct FootprintControlOutput {
  FootprintQpResult solver;
  std::array<FootprintBarrier, kMaxFootprintConstraints> barriers{};
  std::array<double, 3> nominal{}, command{};
  double construction_time{};
};

// Runs only the footprint-specific control path. ROS input selection, fallback,
// publication and trace batching are shared by both formulations in the node.
inline FootprintControlOutput run_footprint_control(
  FootprintSolverPool & pool, const Config & config, const FootprintControlInput & in)
{
  FootprintControlOutput out;
  if (!std::isfinite(in.step_s) || in.step_s <= 0 || !in.obstacles || !in.footprint ||
      in.obstacle_count < 0 || in.obstacle_count > kMaxTotalPoints ||
      in.footprint->empty() || in.footprint->size() > kMaxFootprintPoints) {
    out.solver.reason = "invalid_footprint_input";
    return out;
  }
  const double beta = zoh_gain(in.step_s, config.tracking_tau_s);
  const double yaw_beta = zoh_gain(in.step_s, in.yaw_tracking_tau);
  const double yaw_lower_command = std::max(-config.max_yaw_rate_radps,
    in.previous_yaw_command - config.max_yaw_accel_radps2 * in.step_s);
  const double yaw_upper_command = std::min(config.max_yaw_rate_radps,
    in.previous_yaw_command + config.max_yaw_accel_radps2 * in.step_s);
  const std::array<double, 3> lower{
    std::max(-config.accel_limit_x, (-config.velocity_limit_x - in.measured_x) / beta),
    std::max(-config.accel_limit_y, (-config.velocity_limit_y - in.measured_y) / beta),
    std::max(-config.max_yaw_accel_radps2, (yaw_lower_command - in.yaw_rate) / yaw_beta)};
  const std::array<double, 3> upper{
    std::min(config.accel_limit_x, (config.velocity_limit_x - in.measured_x) / beta),
    std::min(config.accel_limit_y, (config.velocity_limit_y - in.measured_y) / beta),
    std::min(config.max_yaw_accel_radps2, (yaw_upper_command - in.yaw_rate) / yaw_beta)};
  out.nominal = {(in.target_x - in.measured_x) / beta,
    (in.target_y - in.measured_y) / beta, (in.target_yaw - in.yaw_rate) / yaw_beta};
  const auto construction_start = in.trace_enabled ? Clock::now() : Clock::time_point{};
  const int count = build_footprint_barriers(*in.obstacles, in.obstacle_count, *in.footprint,
    in.yaw, {in.measured_x, in.measured_y}, in.yaw_rate, in.margin,
    config.gamma1, config.gamma2, out.barriers);
  if (in.trace_enabled)
    out.construction_time = std::chrono::duration<double>(Clock::now() - construction_start).count();
  out.solver = pool.solve(out.barriers.data(), count, out.nominal, lower, upper,
                          config.slack_penalty, in.trace_enabled);
  if (out.solver.accepted) {
    out.command = {in.measured_x + beta * out.solver.u[0],
      in.measured_y + beta * out.solver.u[1], in.yaw_rate + yaw_beta * out.solver.u[2]};
  }
  return out;
}

}  // namespace go2_cbf_control
