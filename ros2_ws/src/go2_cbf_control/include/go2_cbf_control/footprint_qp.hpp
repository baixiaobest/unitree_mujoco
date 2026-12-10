#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include <osqp.h>
#include "go2_cbf_control/footprint_cbf.hpp"

namespace go2_cbf_control {

constexpr int kMaxFootprintPoints = 8;
constexpr int kMaxFootprintConstraints = 80 * kMaxFootprintPoints;

struct FootprintQpResult {
  bool accepted{};
  bool called{};
  int original_count{}, retained_count{}, capacity{}, iterations{}, status{};
  double solve_time{}, update_time{}, pruning_time{}, max_violation{}, max_slack{};
  std::array<double, 3> u{};
  std::array<double, kMaxFootprintConstraints> slack{};
  std::array<bool, kMaxFootprintConstraints> retained{};
  const char * reason{"not_run"};
};

// Each workspace has a fixed sparse pattern. Barrier rows use three control
// entries and one slack entry; inactive slacks are fixed to zero.
class FootprintWorkspace {
 public:
  FootprintWorkspace(int capacity, double slack_limit, double time_limit,
                     const std::array<double, 3> & weight)
  : capacity_(capacity), variables_(capacity + 3), rows_(2 * capacity + 3),
    slack_limit_(slack_limit), weight_(weight), p_x_(3), p_i_(3), p_p_(variables_ + 1),
    q_(variables_), lower_(rows_, -OSQP_INFTY), upper_(rows_, OSQP_INFTY),
    a_x_(3 * (capacity + 1) + 2 * capacity), warm_x_(variables_), warm_y_(rows_),
    a_i_(a_x_.size()), a_p_(variables_ + 1)
  {
    for (int i = 0; i < 3; ++i) { p_x_[i] = 2 * weight_[i]; p_i_[i] = i; }
    for (int i = 1; i <= variables_; ++i) p_p_[i] = std::min(i, 3);
    int pos = 0;
    for (int col = 0; col < 3; ++col) {
      a_p_[col] = pos;
      for (int row = 0; row < capacity_; ++row) a_i_[pos++] = row;
      a_i_[pos++] = 2 * capacity_ + col;
    }
    for (int i = 0; i < capacity_; ++i) {
      a_p_[3 + i] = pos;
      a_i_[pos++] = i;
      a_i_[pos++] = capacity_ + i;
    }
    a_p_[variables_] = pos;
    // Valid initial rows and explicit entries preserve the complete pattern.
    for (int i = 0; i < capacity_; ++i) {
      lower_[capacity_ + i] = upper_[capacity_ + i] = 0;
    }
    for (int i = 0; i < 3; ++i) {
      a_x_[i * (capacity_ + 1) + capacity_] = 1;
      lower_[2 * capacity_ + i] = -1;
      upper_[2 * capacity_ + i] = 1;
    }
    OSQPData data{};
    data.n = variables_; data.m = rows_;
    data.P = csc_matrix(variables_, variables_, 3, p_x_.data(), p_i_.data(), p_p_.data());
    data.A = csc_matrix(rows_, variables_, static_cast<c_int>(a_x_.size()), a_x_.data(), a_i_.data(), a_p_.data());
    if (!data.P || !data.A) throw std::bad_alloc();
    data.q = q_.data(); data.l = lower_.data(); data.u = upper_.data();
    OSQPSettings settings{}; osqp_set_default_settings(&settings);
    settings.verbose = false; settings.warm_start = true; settings.polish = true;
    settings.adaptive_rho = true; settings.check_termination = 1;
    settings.max_iter = 500; settings.eps_abs = 1e-3; settings.eps_rel = 1e-3;
    settings.time_limit = time_limit;
    const auto status = osqp_setup(&work_, &data, &settings);
    c_free(data.P); c_free(data.A);
    if (status != 0) throw std::runtime_error("Footprint OSQP workspace setup failed");
  }
  ~FootprintWorkspace() { if (work_) osqp_cleanup(work_); }
  FootprintWorkspace(const FootprintWorkspace &) = delete;
  FootprintWorkspace & operator=(const FootprintWorkspace &) = delete;
  int capacity() const { return capacity_; }

  FootprintQpResult solve(const FootprintBarrier * barriers, const int * indices, int count,
    int original_count, const std::array<double, 3> & nominal,
    const std::array<double, 3> & lower, const std::array<double, 3> & upper,
    double penalty, const std::array<double, 3> & previous, bool collect_timing)
  {
    FootprintQpResult result;
    result.called = true; result.capacity = capacity_; result.original_count = original_count;
    result.retained_count = count;
    std::fill(q_.begin(), q_.end(), 0.0);
    std::fill(lower_.begin(), lower_.end(), -OSQP_INFTY);
    std::fill(upper_.begin(), upper_.end(), OSQP_INFTY);
    std::fill(a_x_.begin(), a_x_.end(), 0.0);
    for (int col = 0; col < 3; ++col) {
      q_[col] = -2.0 * weight_[col] * nominal[col];
      a_x_[col * (capacity_ + 1) + capacity_] = 1.0;
      lower_[2 * capacity_ + col] = lower[col];
      upper_[2 * capacity_ + col] = upper[col];
    }
    for (int i = 0; i < capacity_; ++i) {
      const int slack_pos = 3 * (capacity_ + 1) + 2 * i;
      a_x_[slack_pos + 1] = 1.0;
      lower_[capacity_ + i] = 0;
      upper_[capacity_ + i] = i < count ? slack_limit_ : 0;
      if (i >= count) continue;
      const auto & barrier = barriers[indices[i]];
      for (int col = 0; col < 3; ++col) a_x_[col * (capacity_ + 1) + i] = barrier.a[col];
      a_x_[slack_pos] = 1;
      lower_[i] = -barrier.b;
      q_[3 + i] = penalty / original_count;
    }
    const auto start = collect_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (osqp_update_lin_cost(work_, q_.data()) || osqp_update_bounds(work_, lower_.data(), upper_.data()) ||
        osqp_update_A(work_, a_x_.data(), nullptr, static_cast<c_int>(a_x_.size()))) {
      result.reason = "osqp_update_failed"; return result;
    }
    if (collect_timing)
      result.update_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    // Constraint ordering changes as observations change. Preserve only the
    // previous primary solution; stale slacks and duals must never be reused.
    std::fill(warm_x_.begin(), warm_x_.end(), 0);
    std::fill(warm_y_.begin(), warm_y_.end(), 0);
    for (int i = 0; i < 3; ++i) warm_x_[i] = previous[i];
    osqp_warm_start(work_, warm_x_.data(), warm_y_.data());
    osqp_solve(work_);
    result.status = work_->info->status_val;
    result.iterations = work_->info->iter;
    result.solve_time = work_->info->solve_time;
    if (!work_->solution || !work_->solution->x ||
        (result.status != OSQP_SOLVED && result.status != OSQP_SOLVED_INACCURATE &&
         result.status != OSQP_TIME_LIMIT_REACHED && result.status != OSQP_MAX_ITER_REACHED)) {
      result.reason = "osqp_not_solved"; return result;
    }
    for (int i = 0; i < 3; ++i) {
      result.u[i] = work_->solution->x[i];
      if (!std::isfinite(result.u[i])) { result.reason = "nonfinite_solution"; return result; }
      result.max_violation = std::max(result.max_violation,
        std::max(lower[i] - result.u[i], result.u[i] - upper[i]));
      // Remove numerical solver overshoot so the published velocity command
      // remains inside its physical and previous-command limits.
      result.u[i] = std::clamp(result.u[i], lower[i], upper[i]);
    }
    for (int i = 0; i < count; ++i) {
      const double slack = work_->solution->x[3 + i];
      if (!std::isfinite(slack)) { result.reason = "nonfinite_slack"; return result; }
      result.slack[indices[i]] = slack;
      result.max_slack = std::max(result.max_slack, slack);
      const auto & b = barriers[indices[i]];
      const double residual = b.b + b.a[0]*result.u[0] + b.a[1]*result.u[1] + b.a[2]*result.u[2] + slack;
      result.max_violation = std::max({result.max_violation, -residual, -slack, slack - slack_limit_});
    }
    result.accepted = std::isfinite(result.max_violation) && result.max_violation <= 1e-3;
    result.reason = !result.accepted ? "constraint_violation" :
      (result.status == OSQP_TIME_LIMIT_REACHED || result.status == OSQP_MAX_ITER_REACHED ?
        "valid_nonconverged_candidate" : "solved");
    return result;
  }
 private:
  int capacity_, variables_, rows_;
  double slack_limit_;
  std::array<double, 3> weight_;
  OSQPWorkspace * work_{};
  std::vector<c_float> p_x_, q_, lower_, upper_, a_x_, warm_x_, warm_y_;
  std::vector<c_int> p_i_, p_p_, a_i_, a_p_;
};

class FootprintSolverPool {
 public:
  FootprintSolverPool(double slack_limit, double time_limit, const std::array<double, 3> & weight, int max_constraints = kMaxFootprintConstraints) {
    if (max_constraints <= 0 || max_constraints > kMaxFootprintConstraints)
      throw std::invalid_argument("invalid footprint solver capacity");
    for (int capacity : {8, 16, 32, 64, 128, 256, 320, 512})
      if (capacity < max_constraints)
        pool_.push_back(std::make_unique<FootprintWorkspace>(capacity, slack_limit, time_limit, weight));
    pool_.push_back(std::make_unique<FootprintWorkspace>(max_constraints, slack_limit, time_limit, weight));
  }
  FootprintQpResult solve(const FootprintBarrier * barriers, int count,
    const std::array<double, 3> & nominal, const std::array<double, 3> & lower,
    const std::array<double, 3> & upper, double penalty, bool collect_timing = false)
  {
    FootprintQpResult result; result.original_count = count;
    const auto pruning_start = collect_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (count < 0 || count > kMaxFootprintConstraints) { result.reason = "too_many_constraints"; return result; }
    if (!std::isfinite(penalty) || penalty <= 0.0) {
      result.reason = "invalid_slack_penalty"; return result;
    }
    for (int i = 0; i < 3; ++i) {
      if (!std::isfinite(nominal[i]) || !std::isfinite(lower[i]) || !std::isfinite(upper[i]) || lower[i] > upper[i]) {
        result.reason = "invalid_control_box"; return result;
      }
      result.u[i] = std::clamp(nominal[i], lower[i], upper[i]);
    }
    std::array<int, kMaxFootprintConstraints> indices{};
    bool nominal_feasible = true;
    for (int i = 0; i < 3; ++i) nominal_feasible &= nominal[i] >= lower[i] && nominal[i] <= upper[i];
    for (int i = 0; i < count; ++i) {
      const auto & b = barriers[i];
      if (!std::isfinite(b.b) || !std::isfinite(b.a[0]) || !std::isfinite(b.a[1]) || !std::isfinite(b.a[2])) {
        result.reason = "nonfinite_barrier"; return result;
      }
      const double nominal_margin = b.b + b.a[0]*nominal[0] + b.a[1]*nominal[1] + b.a[2]*nominal[2];
      const double minimum_margin = minimum_over_box(b, lower, upper);
      if (!std::isfinite(nominal_margin) || !std::isfinite(minimum_margin)) {
        result.reason = "nonfinite_barrier_evaluation"; return result;
      }
      nominal_feasible &= nominal_margin >= 1e-8;
      if (minimum_margin < 1e-8) {
        result.retained[i] = true;
        indices[result.retained_count++] = i;
      }
    }
    if (collect_timing)
      result.pruning_time = std::chrono::duration<double>(std::chrono::steady_clock::now() - pruning_start).count();
    if (nominal_feasible || result.retained_count == 0) {
      result.accepted = true; result.reason = nominal_feasible ? "nominal_feasible" : "all_pruned";
      previous_ = result.u; return result;
    }
    for (auto & workspace : pool_) if (workspace->capacity() >= result.retained_count) {
      const double pruning_time = result.pruning_time;
      result = workspace->solve(barriers, indices.data(), result.retained_count, count,
                                nominal, lower, upper, penalty, previous_, collect_timing);
      result.pruning_time = pruning_time;
      for (int i = 0; i < result.retained_count; ++i) result.retained[indices[i]] = true;
      // Check every original constraint after correcting numerical box
      // overshoot, including rows omitted by pruning.
      if (result.accepted) {
        for (int i = 0; i < count; ++i) {
          const auto & b = barriers[i];
          const double residual = b.b + b.a[0]*result.u[0] + b.a[1]*result.u[1] +
            b.a[2]*result.u[2] + result.slack[i];
          if (!std::isfinite(residual)) {
            result.accepted = false; result.reason = "nonfinite_barrier_evaluation";
            return result;
          }
          result.max_violation = std::max(result.max_violation, -residual);
        }
        if (result.max_violation > 1e-3) {
          result.accepted = false; result.reason = "original_constraint_violation";
        }
      }
      if (result.accepted) previous_ = result.u;
      return result;
    }
    result.reason = "solver_capacity_exceeded"; return result;
  }
 private:
  std::vector<std::unique_ptr<FootprintWorkspace>> pool_;
  std::array<double, 3> previous_{};
};

}  // namespace go2_cbf_control
