#include <algorithm>
#include <atomic>
#include <thread>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <diagnostic_msgs/msg/diagnostic_status.hpp>
#include <diagnostic_msgs/msg/key_value.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <rclcpp/create_timer.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <std_msgs/msg/bool.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <go2_dds_ros2_bridge_msgs/msg/cbf_control_snapshot.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_memory_snapshot.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_solve_trace_batch.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_footprint_trace_batch.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_timing_trace_batch.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_memory_trace_batch.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_dynamic_snapshot.hpp>
#include <go2_dds_ros2_bridge_msgs/msg/cbf_world_scan.hpp>
#include <osqp.h>

#include "go2_cbf_control/cbf_math.hpp"

#include "go2_cbf_control/cbf_qp.hpp"
#include "go2_cbf_control/footprint_control.hpp"

namespace {
using namespace go2_cbf_control;

class CbfControlNode final : public rclcpp::Node {
 public:
  CbfControlNode() : Node("cbf_control"), config_(read_config()), qp_(config_) {
    formulation_ = config_.cbf_formulation;
    if (formulation_ != "circle" && formulation_ != "footprint")
      throw std::invalid_argument("cbf_formulation must be circle or footprint");
    if (formulation_ == "footprint") {
      const auto xs = declare_parameter<std::vector<double>>("footprint_x_m", {0.22, 0.22, -0.22, -0.22});
      const auto ys = declare_parameter<std::vector<double>>("footprint_y_m", {0.14, -0.14, 0.14, -0.14});
      const auto radii = declare_parameter<std::vector<double>>("footprint_radius_m", {0.27, 0.27, 0.27, 0.27});
      if (xs.empty() || xs.size() > kMaxFootprintPoints || ys.size() != xs.size() || radii.size() != xs.size())
        throw std::invalid_argument("footprint must contain 1–8 matching x, y and radius values");
      footprint_.resize(xs.size());
      for (std::size_t i = 0; i < xs.size(); ++i) {
        if (!std::isfinite(xs[i]) || !std::isfinite(ys[i]) || !std::isfinite(radii[i]) || radii[i] <= 0)
          throw std::invalid_argument("invalid footprint point");
        footprint_[i] = {xs[i], ys[i], radii[i]};
      }
      footprint_yaw_tau_ = declare_parameter<double>("footprint_yaw_tracking_tau_s", 0.30);
      const double x_weight = declare_parameter<double>("footprint_x_weight", 1.0);
      const double y_weight = declare_parameter<double>("footprint_y_weight", 1.0);
      const double yaw_weight = declare_parameter<double>("footprint_yaw_weight", 1.0);
      if (!std::isfinite(footprint_yaw_tau_) || footprint_yaw_tau_ <= 0 ||
          !std::isfinite(x_weight) || x_weight <= 0 || !std::isfinite(y_weight) || y_weight <= 0 ||
          !std::isfinite(yaw_weight) || yaw_weight <= 0)
        throw std::invalid_argument("footprint tracking time and weights must be positive");
      footprint_qp_ = std::make_unique<FootprintSolverPool>(config_.max_cbf_slack,
        config_.solver_time_limit_s, std::array<double, 3>{x_weight, y_weight, yaw_weight},
        static_cast<int>(kMaxTotalPoints * footprint_.size()));
    }
    memory_enabled_ = declare_parameter<bool>("obstacle_memory_enabled", false);
    if (memory_enabled_) {
      memory_max_constraints_ = declare_parameter("memory_max_constraints", kMaxMemoryPoints);
      if (memory_max_constraints_ < 0 || memory_max_constraints_ > kMaxMemoryPoints) {
        throw std::invalid_argument("memory_max_constraints must be between 0 and 16");
      }
      memory_qp_ = std::make_unique<MemoryCbfQp>(config_);
    }
    trace_enabled_ = declare_parameter<bool>("trace_enabled", false);
    if (trace_enabled_) {
      trace_buffer_ = std::make_unique<TraceBuffer>();
      if (formulation_ == "footprint") {
        footprint_trace_buffer_ = std::make_unique<FootprintTraceBuffer>();
        footprint_trace_pub_ = create_publisher<go2_dds_ros2_bridge_msgs::msg::CbfFootprintTraceBatch>(
          "/cbf/footprint_trace", rclcpp::QoS(10).best_effort());
      }
      if (memory_enabled_) memory_trace_buffer_ = std::make_unique<MemoryTraceBuffer>();
      trace_pub_ = create_publisher<go2_dds_ros2_bridge_msgs::msg::CbfSolveTraceBatch>(
        "/cbf/solve_trace", rclcpp::QoS(10).best_effort());
      timing_pub_ = create_publisher<go2_dds_ros2_bridge_msgs::msg::CbfTimingTraceBatch>(
        "/cbf/timing_trace", rclcpp::QoS(10).best_effort());
      if (memory_enabled_) memory_trace_pub_ = create_publisher<go2_dds_ros2_bridge_msgs::msg::CbfMemoryTraceBatch>(
        "/cbf/memory_trace", rclcpp::QoS(10).best_effort());
    }
    rear_quota_ = declare_parameter<bool>("reserve_rear_slots", false);
    if (config_.fallback_linear_decel_mps2 <= 0.0 || config_.fallback_yaw_decel_radps2 <= 0.0) {
      throw std::runtime_error(
        "CBF requires positive fallback_linear_decel_mps2 and "
        "fallback_yaw_decel_radps2 parameters.");
    }
    io_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    control_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    debug_group_ = create_callback_group(rclcpp::CallbackGroupType::Reentrant);
    rclcpp::SubscriptionOptions input_options;
    input_options.callback_group = io_group_;
    const auto qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    policy_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
      config_.policy_topic, qos, [this](geometry_msgs::msg::TwistStamped::SharedPtr message) {
        std::lock_guard<std::mutex> lock(policy_mutex_); policy_ = std::move(message);
      }, input_options);
    goal_region_sub_ = create_subscription<std_msgs::msg::Bool>(
      config_.goal_region_topic, qos, [this](std_msgs::msg::Bool::SharedPtr message) {
        std::lock_guard<std::mutex> lock(goal_region_mutex_);
        in_goal_region_ = message->data;
      }, input_options);
    if (memory_enabled_) {
      memory_sub_ = create_subscription<go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot>(
        "/cbf/memory_snapshot", qos, [this](go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot::SharedPtr message) {
          std::lock_guard<std::mutex> lock(scan_mutex_);
          scan_ = std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot>(message, &message->state);
          memory_snapshot_ = std::move(message);
        }, input_options);
    } else {
      scan_sub_ = create_subscription<go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot>(
        config_.scan_topic, qos, [this](go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot::SharedPtr message) {
          std::lock_guard<std::mutex> lock(scan_mutex_); scan_ = std::move(message);
        }, input_options);
    }
    if (config_.cbf_mode == "dynamic") {
      dynamic_sub_ = create_subscription<go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot>(
        "/cbf/dynamic_snapshot", qos, [this](go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot::SharedPtr message) {
          std::lock_guard<std::mutex> lock(dynamic_mutex_); dynamic_ = std::move(message);
        }, input_options);
    }
    command_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(config_.cmd_topic, rclcpp::QoS(1));
    status_pub_ = create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/cbf/status", rclcpp::QoS(10));
    // Debug data is short-lived; RViz can subscribe with best-effort QoS.
    const auto debug_qos = rclcpp::QoS(rclcpp::KeepLast(1)).best_effort();
    candidate_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/cbf/candidate_points", debug_qos);
    selected_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>("/cbf/selected_points", debug_qos);
    marker_pub_ = create_publisher<visualization_msgs::msg::MarkerArray>("/cbf/debug_markers", debug_qos);
    const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::duration<double>(1.0 / config_.control_hz));
    control_timer_ = rclcpp::create_wall_timer(
      period, std::bind(&CbfControlNode::control_step, this), control_group_, get_node_base_interface().get(),
      get_node_timers_interface().get());
    debug_timer_ = rclcpp::create_wall_timer(
      std::chrono::milliseconds(100), std::bind(&CbfControlNode::publish_debug, this), debug_group_,
      get_node_base_interface().get(), get_node_timers_interface().get());
    last_control_ = Clock::now();
    if (trace_enabled_) trace_thread_ = std::thread([this] { trace_worker(); });
    RCLCPP_INFO(
      get_logger(), "%s CBF active: %.1f Hz, OSQP limit=%.3f ms, publish deadline=%.3f ms.",
      config_.cbf_mode.c_str(), config_.control_hz, config_.solver_time_limit_s * 1e3,
      config_.publish_deadline_s * 1e3);
  }

  ~CbfControlNode() override {
    trace_stop_.store(true, std::memory_order_relaxed);
    if (trace_thread_.joinable()) trace_thread_.join();
  }

 private:
  struct TraceRecord {
    builtin_interfaces::msg::Time stamp{};
    uint64_t sequence{};
    uint32_t scan_sequence{};
    char session[128]{}, status[64]{}, fallback[128]{};
    bool input_valid{}, has_candidate{}, solved{};
    double robot_x{}, robot_y{}, yaw{}, vx{}, vy{}, policy_x{}, policy_y{};
    double command_x{}, command_y{}, command_yaw{}, nominal_x{}, nominal_y{}, ux{}, uy{};
    double margin{}, scan_age{}, state_age{}, policy_age{}, solve_time{}, control_time{};
    double timer_lateness{}, publish_duration{}, callback_to_publish{}, qp_update{};
    double max_slack{};
    std::array<Point, kCandidateBins> candidates{};
    std::array<Point, kMaxTotalPoints> selected{};
    std::array<double, kMaxTotalPoints> slack{};
    int candidate_count{}, selected_count{};
  };
  // Keep the large cell history out of the ordinary trace ring. Both rings
  // share the same producer/consumer indices and are published together.
  struct MemoryTraceRecord {
    struct MemoryCell { double x, y, z, observed_at; bool selected, represented_by_existing; };
    std::array<MemoryCell, 1000> memory_cells{};
    std::size_t memory_count{};
    double memory_cell_size{};
    uint64_t memory_capacity_hits{}, memory_evictions{}, memory_cleared{}, memory_expired{}, memory_out_of_range{};
  };
  struct TraceBuffer {
    static constexpr size_t capacity = 256;
    std::array<TraceRecord, capacity> records{};
    std::atomic<size_t> write{0}, read{0};
    std::atomic<uint64_t> dropped{0};
  };
  static_assert(sizeof(TraceRecord) < 24000, "Ordinary traces must not reserve per-cell memory history");
  struct MemoryTraceBuffer {
    std::array<MemoryTraceRecord, TraceBuffer::capacity> records{};
  };
  struct FootprintTraceRecord {
    std::array<FootprintBarrier, kMaxFootprintConstraints> barriers{};
    std::array<double, kMaxFootprintConstraints> slack{};
    std::array<bool, kMaxFootprintConstraints> retained{};
    std::array<double, 3> u{};
    int original_count{}, retained_count{}, capacity{}, original_obstacles{};
    double yaw_rate{}, construction_time{}, pruning_time{};
  };
  struct FootprintTraceBuffer {
    std::array<FootprintTraceRecord, TraceBuffer::capacity> records{};
  };
  void trace_worker() {
    using Batch = go2_dds_ros2_bridge_msgs::msg::CbfSolveTraceBatch;
    while (!trace_stop_.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      Batch batch;
      batch.header.stamp = now();
      go2_dds_ros2_bridge_msgs::msg::CbfTimingTraceBatch timing_batch;
      timing_batch.header = batch.header;
      go2_dds_ros2_bridge_msgs::msg::CbfMemoryTraceBatch memory_batch;
      memory_batch.header = batch.header;
      go2_dds_ros2_bridge_msgs::msg::CbfFootprintTraceBatch footprint_batch;
      footprint_batch.header = batch.header;
      auto & buffer = *trace_buffer_;
      size_t read = buffer.read.load(std::memory_order_relaxed);
      const size_t end = buffer.write.load(std::memory_order_acquire);
      while (read != end) {
        const auto & item = buffer.records[read % TraceBuffer::capacity];
        go2_dds_ros2_bridge_msgs::msg::CbfSolveTrace out;
        out.stamp = item.stamp; out.sequence = item.sequence; out.scan_sequence = item.scan_sequence;
        out.session = item.session;
        out.status = formulation_ == "footprint" ? std::string("footprint:") + item.status : item.status;
        out.fallback_reason = item.fallback;
        out.input_valid = item.input_valid; out.has_candidate = item.has_candidate; out.solved = item.solved;
        out.robot_x = item.robot_x; out.robot_y = item.robot_y; out.yaw = item.yaw;
        out.measured_vx = item.vx; out.measured_vy = item.vy; out.policy_x = item.policy_x; out.policy_y = item.policy_y;
        out.command_x = item.command_x; out.command_y = item.command_y; out.command_yaw = item.command_yaw;
        out.nominal_x = item.nominal_x; out.nominal_y = item.nominal_y; out.solution_x = item.ux; out.solution_y = item.uy;
        out.margin = item.margin; out.gamma1 = config_.gamma1; out.gamma2 = config_.gamma2;
        out.max_slack = item.max_slack; out.scan_age = item.scan_age; out.state_age = item.state_age;
        out.policy_age = item.policy_age; out.solve_time = item.solve_time; out.control_time = item.control_time;
        for (int i = 0; i < item.candidate_count; ++i) {
          out.candidate_x.push_back(item.candidates[i].x); out.candidate_y.push_back(item.candidates[i].y);
        }
        for (int i = 0; i < item.selected_count; ++i) {
          const auto & point = item.selected[i];
          const double rx = item.robot_x - point.x, ry = item.robot_y - point.y;
          out.selected_x.push_back(point.x); out.selected_y.push_back(point.y); out.selected_static.push_back(point.is_static);
          out.obstacle_vx.push_back(point.velocity_x); out.obstacle_vy.push_back(point.velocity_y);
          out.row_a_x.push_back(2.0 * rx); out.row_a_y.push_back(2.0 * ry);
          out.row_b.push_back(dynamic_barrier_offset(rx, ry, item.vx, item.vy, point.velocity_x, point.velocity_y,
                                                   config_.gamma1, config_.gamma2, item.margin + point.margin_adjustment));
          out.slack.push_back(item.slack[i]);
        }
        if (footprint_trace_buffer_) {
          const auto & fp = footprint_trace_buffer_->records[read % TraceBuffer::capacity];
          go2_dds_ros2_bridge_msgs::msg::CbfFootprintTrace footprint_out;
          footprint_out.stamp = item.stamp; footprint_out.sequence = item.sequence;
          footprint_out.formulation = "footprint";
          footprint_out.measured_yaw_rate = fp.yaw_rate;
          footprint_out.solution_yaw_accel = fp.u[2];
          footprint_out.footprint_original_count = fp.original_count;
          footprint_out.footprint_retained_count = fp.retained_count;
          footprint_out.footprint_solver_capacity = fp.capacity;
          footprint_out.footprint_construction_time = fp.construction_time;
          footprint_out.footprint_pruning_time = fp.pruning_time;
          for (const auto & point : footprint_) {
            footprint_out.footprint_x.push_back(point.x); footprint_out.footprint_y.push_back(point.y);
            footprint_out.footprint_radius.push_back(point.radius);
          }
          for (int i = 0; i < fp.original_count; ++i) {
            const auto & barrier = fp.barriers[i];
            footprint_out.footprint_obstacle_index.push_back(i / footprint_.size());
            footprint_out.footprint_point_index.push_back(i % footprint_.size());
            footprint_out.footprint_obstacle_memory.push_back(i / footprint_.size() >= fp.original_obstacles);
            footprint_out.footprint_retained.push_back(fp.retained[i]);
            footprint_out.footprint_a_x.push_back(barrier.a[0]); footprint_out.footprint_a_y.push_back(barrier.a[1]);
            footprint_out.footprint_a_yaw.push_back(barrier.a[2]); footprint_out.footprint_b.push_back(barrier.b);
            footprint_out.footprint_slack.push_back(fp.slack[i]);
            footprint_out.footprint_margin.push_back(barrier.b + barrier.a[0]*fp.u[0] +
              barrier.a[1]*fp.u[1] + barrier.a[2]*fp.u[2]);
          }
          footprint_batch.records.push_back(std::move(footprint_out));
        }
        batch.records.push_back(std::move(out));
        go2_dds_ros2_bridge_msgs::msg::CbfTimingTrace timing;
        timing.stamp = item.stamp; timing.sequence = item.sequence;
        timing.timer_lateness = item.timer_lateness;
        timing.publish_duration = item.publish_duration;
        timing.callback_to_publish = item.callback_to_publish;
        timing.qp_update_time = item.qp_update;
        timing_batch.records.push_back(std::move(timing));
        if (memory_enabled_) {
          const auto & memory_item = memory_trace_buffer_->records[read % TraceBuffer::capacity];
          go2_dds_ros2_bridge_msgs::msg::CbfMemoryTrace trace;
          trace.stamp = item.stamp; trace.sequence = item.sequence;
          trace.cell_size_m = memory_item.memory_cell_size;
          trace.capacity_hits = memory_item.memory_capacity_hits; trace.evictions = memory_item.memory_evictions;
          trace.cleared = memory_item.memory_cleared; trace.expired = memory_item.memory_expired;
          trace.out_of_range = memory_item.memory_out_of_range;
          for (std::size_t i = 0; i < memory_item.memory_count; ++i) {
            const auto & cell = memory_item.memory_cells[i];
            trace.x.push_back(cell.x); trace.y.push_back(cell.y); trace.z.push_back(cell.z);
            trace.observed_at.push_back(cell.observed_at); trace.selected.push_back(cell.selected);
            trace.represented_by_existing.push_back(cell.represented_by_existing);
          }
          memory_batch.records.push_back(std::move(trace));
        }
        ++read;
      }
      buffer.read.store(read, std::memory_order_release);
      batch.dropped_records = buffer.dropped.load(std::memory_order_relaxed);
      if (!batch.records.empty()) {
        trace_pub_->publish(batch);
        timing_pub_->publish(timing_batch);
        if (memory_trace_pub_) memory_trace_pub_->publish(memory_batch);
        if (footprint_trace_pub_) footprint_trace_pub_->publish(footprint_batch);
      }
    }
  }
  Config read_config() {
    Config config;
    config.policy_topic = declare_parameter<std::string>("policy_topic", "/policy_vel");
    config.goal_region_topic = declare_parameter<std::string>(
      "goal_region_topic", "/navigation/in_goal_region");
    config.scan_topic = declare_parameter<std::string>("scan_topic", "/cbf/snapshot");
    config.cmd_topic = declare_parameter<std::string>("cmd_topic", "/cmd_vel");
    config.cbf_mode = declare_parameter<std::string>("cbf_mode", "static");
    config.cbf_formulation = declare_parameter<std::string>("cbf_formulation", "circle");
    if (config.cbf_formulation != "circle" && config.cbf_formulation != "footprint")
      throw std::runtime_error("cbf_formulation must be circle or footprint.");
    if (config.cbf_mode != "static" && config.cbf_mode != "dynamic") {
      throw std::runtime_error("cbf_mode must be static or dynamic.");
    }
    config.control_hz = declare_parameter<double>("control_hz", 50.0);
    config.solver_time_limit_s = declare_parameter<double>("solver_time_limit_s", 0.010);
    config.publish_deadline_s = declare_parameter<double>("publish_deadline_s", 0.015);
    config.policy_timeout_s = declare_parameter<double>("policy_timeout_s", 0.25);
    config.velocity_timeout_s = declare_parameter<double>("state_timeout_s", 0.10);
    config.max_interpolation_gap_s = declare_parameter<double>("max_interpolation_gap_s", 0.10);
    config.scan_timeout_s = declare_parameter<double>("scan_timeout_s", 0.25);
    config.d_margin_m = declare_parameter<double>("d_margin_m", 0.70);
    config.d_cbf_active_m = declare_parameter<double>("d_cbf_active_m", 5.0);
    config.gamma1 = declare_parameter<double>("gamma1", 2.0);
    config.gamma2 = declare_parameter<double>("gamma2", 2.0);
    config.kp_x = declare_parameter<double>("kp_x", 8.0);
    config.kp_y = declare_parameter<double>("kp_y", 8.0);
    config.goal_region_kp = declare_parameter<double>("goal_region_kp", 2.0);
    config.accel_limit_x = declare_parameter<double>("accel_limit_x", 5.0);
    config.accel_limit_y = declare_parameter<double>("accel_limit_y", 5.0);
    config.velocity_limit_x = declare_parameter<double>("velocity_limit_x", 1.5);
    config.velocity_limit_y = declare_parameter<double>("velocity_limit_y", 1.5);
    config.max_yaw_rate_radps = declare_parameter<double>("max_yaw_rate_radps", 0.6);
    config.max_yaw_accel_radps2 = declare_parameter<double>("max_yaw_accel_radps2", 1.0);
    config.enable_navigation_slew = declare_parameter<bool>("enable_navigation_slew", true);
    config.a_nav_mps2 = declare_parameter<double>("a_nav", 2.0);
    config.planar_deadzone_mps = declare_parameter<double>("planar_deadzone_mps", 0.1);
    config.yaw_deadzone_radps = declare_parameter<double>("yaw_deadzone_radps", 0.1);
    config.tracking_tau_s = declare_parameter<double>("tracking_tau_s", 0.30);
    config.max_lidar_points = declare_parameter<int>("max_lidar_points", 64);
    config.slack_penalty = declare_parameter<double>("slack_penalty", 1000.0);
    config.max_cbf_slack = declare_parameter<double>("max_cbf_slack", 0.05);
    const double footprint_margin = declare_parameter<double>("footprint_d_margin_m", 0.1);
    const double footprint_gamma1 = declare_parameter<double>("footprint_gamma1", 2.0);
    const double footprint_gamma2 = declare_parameter<double>("footprint_gamma2", 2.0);
    const double footprint_tau = declare_parameter<double>("footprint_tracking_tau_s", 0.30);
    const double footprint_penalty = declare_parameter<double>("footprint_slack_penalty", 1000.0);
    const double footprint_max_slack = declare_parameter<double>("footprint_max_cbf_slack", 0.0);
    const double footprint_time_limit = declare_parameter<double>("footprint_solver_time_limit_s", 0.010);
    if (config.cbf_formulation == "footprint") {
      config.d_margin_m = footprint_margin;
      config.gamma1 = footprint_gamma1; config.gamma2 = footprint_gamma2;
      config.tracking_tau_s = footprint_tau;
      config.slack_penalty = footprint_penalty; config.max_cbf_slack = footprint_max_slack;
      config.solver_time_limit_s = footprint_time_limit;
    }
    config.bad_solve_grace_s = declare_parameter<double>("bad_solve_grace_s", 0.25);
    config.fallback_linear_decel_mps2 = declare_parameter<double>("fallback_linear_decel_mps2", 0.5);
    config.fallback_yaw_decel_radps2 = declare_parameter<double>("fallback_yaw_decel_radps2", 1.0);
    if (config.velocity_timeout_s <= 0.0 || config.max_interpolation_gap_s <= 0.0 || config.scan_timeout_s <= 0.0 || config.control_hz <= 0.0 || config.solver_time_limit_s <= 0.0 || config.publish_deadline_s <= config.solver_time_limit_s ||
        config.tracking_tau_s <= 0.0 || config.d_margin_m <= 0.0 || config.d_cbf_active_m < config.d_margin_m ||
        config.gamma1 <= 0.0 || config.gamma2 <= 0.0 || config.kp_x <= 0.0 || config.kp_y <= 0.0 ||
        config.goal_region_kp <= 0.0 ||
        config.accel_limit_x <= 0.0 || config.accel_limit_y <= 0.0 || config.velocity_limit_x <= 0.0 ||
        config.velocity_limit_y <= 0.0 || config.max_yaw_rate_radps <= 0.0 ||
        config.max_yaw_accel_radps2 <= 0.0 || config.slack_penalty <= 0.0 ||
        config.a_nav_mps2 <= 0.0 ||
        config.planar_deadzone_mps < 0.0 || config.yaw_deadzone_radps < 0.0 ||
        config.max_cbf_slack < 0.0 || config.bad_solve_grace_s <= 0.0 ||
        config.goal_region_topic.empty()) {
      throw std::runtime_error("Invalid static CBF timing or physical parameters.");
    }
    return config;
  }

  bool try_copy_policy(std::shared_ptr<geometry_msgs::msg::TwistStamped> & destination) {
    std::unique_lock<std::mutex> lock(policy_mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !policy_) return false;
    destination = policy_;
    return true;
  }

  bool try_copy_scan(std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot> & destination,
                     std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot> & memory) {
    std::unique_lock<std::mutex> lock(scan_mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !scan_) return false;
    destination = scan_;
    memory = memory_snapshot_;
    return true;
  }

  bool try_copy_dynamic(std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot> & destination) {
    std::unique_lock<std::mutex> lock(dynamic_mutex_, std::try_to_lock);
    if (!lock.owns_lock() || !dynamic_) return false;
    destination = dynamic_;
    return true;
  }

  const char * dynamic_rejection_reason(
    const go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot & dynamic,
    const go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot & current) const {
    const auto & base = dynamic.base;
    if (!dynamic.valid) return "dynamic_preparation_failed";
    if (!base.valid || base.session_id != current.session_id ||
        base.scan.session_id != base.session_id || base.header.frame_id != "cbf_world" ||
        base.scan.header.frame_id != "cbf_world" || base.scan.sequence != current.scan.sequence ||
        rclcpp::Time(base.scan.header.stamp) != rclcpp::Time(current.scan.header.stamp)) {
      return "dynamic_capture_or_session_mismatch";
    }
    if (rclcpp::Time(base.header.stamp) > now() ||
        rclcpp::Time(base.header.stamp) < rclcpp::Time(base.scan.header.stamp) ||
        ros_age_s(base.header.stamp) > config_.velocity_timeout_s ||
        ros_age_s(base.scan.scan_start) > config_.scan_timeout_s ||
        !std::isfinite(base.robot_yaw) || !std::isfinite(base.robot_xy_m[0]) ||
        !std::isfinite(base.robot_xy_m[1]) || !std::isfinite(base.velocity_xy_mps[0]) ||
        !std::isfinite(base.velocity_xy_mps[1]) || !std::isfinite(base.interpolation_gap_s) ||
        base.interpolation_gap_s < 0.0 || base.interpolation_gap_s > config_.max_interpolation_gap_s) {
      return "dynamic_state_stale_or_invalid";
    }
    for (int index = 0; index < kFrontScanBins; ++index) {
      if (dynamic.reflection_hits[index] > 1) return "dynamic_reflection_mask_invalid";
      if (dynamic.reflection_hits[index] &&
          (!std::isfinite(dynamic.front_points_xy_m[2 * index]) ||
           !std::isfinite(dynamic.front_points_xy_m[2 * index + 1]) ||
           !std::isfinite(dynamic.front_velocity_xy_mps[2 * index]) ||
           !std::isfinite(dynamic.front_velocity_xy_mps[2 * index + 1]))) {
        return "dynamic_nonfinite_obstacle";
      }
    }
    return nullptr;
  }

  std::optional<bool> try_copy_goal_region() {
    std::unique_lock<std::mutex> lock(goal_region_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return std::nullopt;
    return in_goal_region_;
  }

  double ros_age_s(const builtin_interfaces::msg::Time & stamp) const {
    const auto stamp_ns = rclcpp::Time(stamp).nanoseconds();
    if (stamp_ns <= 0) return std::numeric_limits<double>::infinity();
    return std::max(0.0, (now().nanoseconds() - stamp_ns) * 1.0e-9);
  }

  bool select_points(
    const go2_dds_ros2_bridge_msgs::msg::CbfWorldScan & scan,
    const double robot_x, const double robot_y, const double robot_yaw,
    const go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot * dynamic,
    std::array<Point, kMaxTotalPoints> & selected, int & selected_count,
    std::array<Point, kCandidateBins> & candidates, int & candidate_count,
    int & front_candidate_count, int & static_candidate_count) const
  {
    candidate_count = front_candidate_count = static_candidate_count = 0;
    const auto append_hit = [&](const double x_value, const double y_value, const uint8_t hit,
                                const bool is_static, const double vx = 0.0, const double vy = 0.0) {
      if (hit > 1) return false;
      if (hit == 0) return true;
      const double x = x_value - robot_x;
      const double y = y_value - robot_y;
      const double range = std::hypot(x, y);
      if (!std::isfinite(x) || !std::isfinite(y) || range <= 1.0e-4 || range > config_.d_cbf_active_m) return true;
      candidates[candidate_count++] = {x, y, range, is_static, vx, vy};
      if (is_static) ++static_candidate_count;
      else ++front_candidate_count;
      return true;
    };
    for (int index = 0; index < kFrontScanBins; ++index) {
      if (dynamic) {
        if (!append_hit(dynamic->front_points_xy_m[2 * index], dynamic->front_points_xy_m[2 * index + 1],
            dynamic->reflection_hits[index], false, dynamic->front_velocity_xy_mps[2 * index],
            dynamic->front_velocity_xy_mps[2 * index + 1])) return false;
      } else if (!append_hit(scan.points_xy_m[2 * index], scan.points_xy_m[2 * index + 1],
                            scan.hits[index], false)) return false;
    }
    for (int index = 0; index < kStaticScanBins; ++index) {
      if (!append_hit(
          scan.static_points_xy_m[2 * index], scan.static_points_xy_m[2 * index + 1], scan.static_hits[index], true)) return false;
    }
    std::sort(candidates.begin(), candidates.begin() + candidate_count, [](const Point & left, const Point & right) {
      return left.range < right.range;
    });
    if (!rear_quota_) {
      selected_count = std::min(candidate_count, kMaxPoints);
      for (int index = 0; index < selected_count; ++index) selected[index] = candidates[index];
      return true;
    }
    // Preserve 16 rear slots when hits exist, without wasting unused slots.
    std::array<bool, kCandidateBins> used{};
    selected_count = 0;
    // First choose the closest hit in each of 16 rear angular sectors.
    for (int sector = 0; sector < 16 && selected_count < 16; ++sector) {
      int best = -1;
      for (int i = 0; i < candidate_count; ++i) {
        if (!candidates[i].is_static || used[i]) continue;
        const double c = std::cos(robot_yaw), s = std::sin(robot_yaw);
        const double bx = c * candidates[i].x + s * candidates[i].y;
        const double by = -s * candidates[i].x + c * candidates[i].y;
        const double angle = std::atan2(by, -bx);
        const int bin = std::clamp(static_cast<int>((angle / M_PI + 0.5) * 16), 0, 15);
        if (bin == sector && (best < 0 || candidates[i].range < candidates[best].range)) best = i;
      }
      if (best >= 0) { selected[selected_count++] = candidates[best]; used[best] = true; }
    }
    for (int i = 0; i < candidate_count && selected_count < 16; ++i) {
      if (candidates[i].is_static && !used[i]) { selected[selected_count++] = candidates[i]; used[i] = true; }
    }
    int front_count = 0;
    for (int i = 0; i < candidate_count && front_count < 48 && selected_count < kMaxPoints; ++i) {
      if (!candidates[i].is_static) { selected[selected_count++] = candidates[i]; used[i] = true; ++front_count; }
    }
    for (int i = 0; i < candidate_count && selected_count < kMaxPoints; ++i) {
      if (!used[i]) selected[selected_count++] = candidates[i];
    }
    return true;
  }

  bool select_memory_points(
    const go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot & memory,
    const double robot_x, const double robot_y, const double yaw,
    std::array<Point, kMaxTotalPoints> & selected, int & selected_count,
    std::array<bool, 1000> & selected_memory, std::array<bool, 1000> & represented_memory,
    const double now_seconds) const
  {
    const std::size_t count = memory.x.size();
    if (!std::isfinite(memory.max_age_s) || memory.max_age_s <= 0 || !std::isfinite(memory.cell_size_m) ||
        memory.cell_size_m <= 0 || memory.cell_size_m > 1.0 || count > 1000 || memory.y.size() != count || memory.z.size() != count ||
        memory.observed_at.size() != count) return false;
    struct Candidate { std::size_t index; double distance; int sector; };
    std::array<Candidate, 1000> eligible{};
    std::size_t eligible_count = 0;
    const double c = std::cos(yaw), s = std::sin(yaw);
    for (std::size_t i = 0; i < count; ++i) {
      if (!std::isfinite(memory.x[i]) || !std::isfinite(memory.y[i]) ||
          !std::isfinite(memory.z[i]) || !std::isfinite(memory.observed_at[i])) return false;
      if (memory.observed_at[i] > now_seconds + 0.001) return false;
      if (now_seconds - memory.observed_at[i] > memory.max_age_s) continue;
      const double x = memory.x[i] - robot_x, y = memory.y[i] - robot_y;
      const double bx = c * x + s * y, by = -s * x + c * y;
      if (bx >= 0) continue;
      const double distance = std::hypot(x, y);
      if (distance <= 1e-4 || distance > config_.d_cbf_active_m) continue;
      const double cell_x = std::floor(memory.x[i] / memory.cell_size_m);
      const double cell_y = std::floor(memory.y[i] / memory.cell_size_m);
      bool duplicate = false;
      for (int j = 0; j < selected_count; ++j) {
        // A moving-object constraint is not equivalent to a static memory
        // constraint, even if their positions occupy the same cell.
        if (selected[j].velocity_x != 0.0 || selected[j].velocity_y != 0.0) continue;
        const double sx = selected[j].x + robot_x, sy = selected[j].y + robot_y;
        const bool same_cell = cell_x == std::floor(sx / memory.cell_size_m) &&
                               cell_y == std::floor(sy / memory.cell_size_m);
        if (same_cell) {
          selected[j].margin_adjustment = std::max(selected[j].margin_adjustment,
                                                   std::sqrt(2.0) * memory.cell_size_m);
          represented_memory[i] = true;
          duplicate = true;
          break;
        }
      }
      if (duplicate) continue;
      const int sector = std::clamp(static_cast<int>((std::atan2(by, -bx) / M_PI + 0.5) * 16), 0, 15);
      eligible[eligible_count++] = {i, distance, sector};
    }
    std::sort(eligible.begin(), eligible.begin() + eligible_count, [](const auto & a, const auto & b) {
      return a.distance == b.distance ? a.index < b.index : a.distance < b.distance;
    });
    std::array<bool, 16> sectors{};
    std::array<bool, 1000> used{};
    int added = 0;
    auto append = [&](const Candidate & item) {
      selected[selected_count++] = {memory.x[item.index] - robot_x, memory.y[item.index] - robot_y,
                                    item.distance, true, 0.0, 0.0, std::sqrt(2.0) * memory.cell_size_m};
      used[item.index] = true;
      selected_memory[item.index] = true;
      ++added;
    };
    for (std::size_t i = 0; i < eligible_count && added < memory_max_constraints_; ++i) {
      const auto & item = eligible[i];
      if (!sectors[item.sector]) { sectors[item.sector] = true; append(item); }
    }
    for (std::size_t i = 0; i < eligible_count && added < memory_max_constraints_; ++i) {
      if (!used[eligible[i].index]) append(eligible[i]);
    }
    return true;
  }

  // Solved and time-limited iterates must satisfy the actual unscaled QP rows.
  // Output deadzones/fallback happen later and are not certified by this check.
  const char * normal_solution_validation_failure(const SolverResult & result, const int count) const
  {
    return validate_candidate(result, count, config_.max_cbf_slack);
  }

  void control_step() {
    const auto start = Clock::now();
    const double expected_step_s = 1.0 / config_.control_hz;
    const double step_s = std::max(0.0, std::chrono::duration<double>(start - last_control_).count());
    const double timer_lateness_s = std::max(0.0, step_s - expected_step_s);
    last_control_ = start;
    std::shared_ptr<geometry_msgs::msg::TwistStamped> policy;
    std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot> scan;
    std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot> memory;
    std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot> dynamic;
    const bool in_goal_region = try_copy_goal_region().value_or(false);
    const bool inputs_available = try_copy_policy(policy) && try_copy_scan(scan, memory);
    bool dynamic_active = false;
    std::string dynamic_reason = config_.cbf_mode == "static" ? "static_selected" : "dynamic_unavailable";
    if (config_.cbf_mode == "dynamic" && scan && try_copy_dynamic(dynamic)) {
      const char * rejection = dynamic_rejection_reason(*dynamic, *scan);
      if (rejection == nullptr) {
        scan = std::make_shared<go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot>(dynamic->base);
        dynamic_active = true;
        dynamic_reason = "dynamic_active";
      } else {
        dynamic_reason = rejection;
        if (!dynamic->valid && !dynamic->reason.empty()) dynamic_reason += ": " + dynamic->reason;
      }
    }
    const double policy_age = policy ? ros_age_s(policy->header.stamp) : std::numeric_limits<double>::infinity();
    const double velocity_age = scan ? ros_age_s(scan->header.stamp) : std::numeric_limits<double>::infinity();
    const double scan_age = scan ? ros_age_s(scan->scan.scan_start) : std::numeric_limits<double>::infinity();
    const bool valid_headers = policy && scan && scan->valid && policy->header.frame_id == "base_link" &&
      scan->header.frame_id == "cbf_world" && scan->scan.header.frame_id == "cbf_world" &&
      !scan->session_id.empty() && scan->session_id == scan->scan.session_id &&
      rclcpp::Time(scan->header.stamp).nanoseconds() <= now().nanoseconds() &&
      rclcpp::Time(scan->header.stamp).nanoseconds() >= rclcpp::Time(scan->scan.header.stamp).nanoseconds() &&
      rclcpp::Time(scan->scan.header.stamp).nanoseconds() >= rclcpp::Time(scan->scan.scan_start).nanoseconds() &&
      std::isfinite(scan->robot_yaw) && std::isfinite(scan->robot_xy_m[0]) && std::isfinite(scan->robot_xy_m[1]) &&
      std::isfinite(scan->interpolation_gap_s) && scan->interpolation_gap_s >= 0.0 && scan->interpolation_gap_s <= config_.max_interpolation_gap_s;
    if (scan && scan->session_id != active_session_) {
      active_session_ = scan->session_id;
      last_command_x_ = last_command_y_ = last_command_wz_ = 0.0;
      filtered_policy_x_ = filtered_policy_y_ = yaw_governor_state_wz_ = 0.0;
    }
    const double yaw = scan ? scan->robot_yaw : 0.0;
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    bool healthy = inputs_available && valid_headers && policy_age <= config_.policy_timeout_s &&
      velocity_age <= config_.velocity_timeout_s && scan_age <= config_.scan_timeout_s && timer_lateness_s <= config_.publish_deadline_s;
    const char * fallback_reason = "healthy";
    if (!inputs_available) fallback_reason = "input_snapshot_unavailable";
    else if (!valid_headers) fallback_reason = "invalid_frame_or_scan_timestamps";
    else if (policy_age > config_.policy_timeout_s) fallback_reason = "policy_stale";
    else if (velocity_age > config_.velocity_timeout_s) fallback_reason = "velocity_stale";
    else if (scan_age > config_.scan_timeout_s) fallback_reason = "scan_stale";
    else if (timer_lateness_s > config_.publish_deadline_s) fallback_reason = "timer_late";
    std::array<Point, kMaxTotalPoints> selected{};
    int selected_count = 0;
    std::optional<std::array<bool, 1000>> selected_memory;
    std::optional<std::array<bool, 1000>> represented_memory;
    if (memory_enabled_) { selected_memory.emplace(); represented_memory.emplace(); }
    std::array<Point, kCandidateBins> candidates{};
    int candidate_count = 0;
    int front_candidate_count = 0;
    int static_candidate_count = 0;
    SolverResult result;
    bool qp_called = false;
    std::optional<FootprintControlOutput> footprint_output;
    double nominal_x = 0.0, nominal_y = 0.0, margin = config_.d_margin_m;
    double policy_target_x = filtered_policy_x_, policy_target_y = filtered_policy_y_;
    double measured_x = 0.0, measured_y = 0.0, command_x = 0.0, command_y = 0.0, command_wz = 0.0;
    if (healthy) {
      measured_x = cy * scan->velocity_xy_mps[0] + sy * scan->velocity_xy_mps[1];
      measured_y = -sy * scan->velocity_xy_mps[0] + cy * scan->velocity_xy_mps[1];
      if (formulation_ == "footprint" && (!scan->yaw_rate_valid || !std::isfinite(scan->yaw_rate_radps))) {
        healthy = false;
        fallback_reason = "yaw_rate_unavailable";
      } else if (!std::isfinite(measured_x) || !std::isfinite(measured_y) ||
          !std::isfinite(policy->twist.linear.x) || !std::isfinite(policy->twist.linear.y) ||
          !std::isfinite(policy->twist.angular.z)) {
        healthy = false;
        fallback_reason = "nonfinite_input";
      }
    }
    if (healthy) {
      healthy = select_points(
        scan->scan, scan->robot_xy_m[0], scan->robot_xy_m[1], yaw, dynamic_active ? dynamic.get() : nullptr,
        selected, selected_count, candidates, candidate_count, front_candidate_count, static_candidate_count);
      if (!healthy) fallback_reason = "malformed_scan";
    }
    const int original_selected_count = selected_count;
    if (healthy && memory_enabled_) {
      healthy = memory && select_memory_points(*memory, scan->robot_xy_m[0], scan->robot_xy_m[1],
                                                yaw, selected, selected_count, *selected_memory,
                                                *represented_memory, now().seconds());
      if (!healthy) fallback_reason = "malformed_memory_snapshot";
    }
    if (healthy) {
      const double zoh = go2_cbf_control::zoh_gain(step_s, config_.tracking_tau_s);
      const double kp_x = in_goal_region ? config_.goal_region_kp : config_.kp_x;
      const double kp_y = in_goal_region ? config_.goal_region_kp : config_.kp_y;
      // Non-standard deployment heuristic: slew only the planar navigation
      // reference, before the CBF QP. This does not change CBF constraints or
      // guarantee a slew bound on /cmd_vel. The filter advances only for an
      // accepted control tick, and does not alter yaw or raw policy diagnostics.
      const auto target = go2_cbf_control::planar_policy_reference(
        config_.enable_navigation_slew, policy->twist.linear.x, policy->twist.linear.y,
        filtered_policy_x_, filtered_policy_y_, config_.a_nav_mps2, step_s);
      policy_target_x = target[0];
      policy_target_y = target[1];
      nominal_x = std::clamp(kp_x * (policy_target_x - measured_x), -config_.accel_limit_x, config_.accel_limit_x);
      nominal_y = std::clamp(kp_y * (policy_target_y - measured_y), -config_.accel_limit_y, config_.accel_limit_y);
      const double lower_x = std::max(-config_.accel_limit_x, (-config_.velocity_limit_x - measured_x) / zoh);
      const double lower_y = std::max(-config_.accel_limit_y, (-config_.velocity_limit_y - measured_y) / zoh);
      const double upper_x = std::min(config_.accel_limit_x, (config_.velocity_limit_x - measured_x) / zoh);
      const double upper_y = std::min(config_.accel_limit_y, (config_.velocity_limit_y - measured_y) / zoh);
      if (formulation_ == "footprint") {
        FootprintControlInput input;
        input.step_s = step_s; input.yaw = yaw; input.yaw_rate = scan->yaw_rate_radps;
        input.previous_yaw_command = last_command_wz_;
        input.measured_x = measured_x; input.measured_y = measured_y;
        input.target_x = policy_target_x; input.target_y = policy_target_y;
        input.target_yaw = policy->twist.angular.z;
        input.margin = margin; input.yaw_tracking_tau = footprint_yaw_tau_;
        input.obstacles = &selected; input.obstacle_count = selected_count;
        input.footprint = &footprint_; input.trace_enabled = trace_enabled_;
        footprint_output = run_footprint_control(*footprint_qp_, config_, input);
        const auto & fp = footprint_output->solver;
        nominal_x = footprint_output->nominal[0]; nominal_y = footprint_output->nominal[1];
        qp_called = fp.called;
        healthy = fp.accepted;
        result.status_text = fp.reason;
        result.has_candidate = healthy;
        result.solved = healthy && (!fp.called || fp.status == OSQP_SOLVED || fp.status == OSQP_SOLVED_INACCURATE);
        result.status = fp.status;
        result.timed_out_or_iter_limit = fp.called &&
          (fp.status == OSQP_TIME_LIMIT_REACHED || fp.status == OSQP_MAX_ITER_REACHED);
        result.update_ok = healthy;
        result.iterations = fp.iterations;
        result.solve_time_s = fp.solve_time; result.update_time_s = fp.update_time;
        result.max_slack = fp.max_slack; result.max_constraint_violation = fp.max_violation;
        result.original_constraints = fp.original_count; result.retained_constraints = fp.retained_count;
        result.workspace_capacity = fp.capacity;
        if (!healthy) fallback_reason = fp.reason;
        else {
          command_x = footprint_output->command[0]; command_y = footprint_output->command[1];
          command_wz = footprint_output->command[2];
          result.u_x = cy * fp.u[0] - sy * fp.u[1];
          result.u_y = sy * fp.u[0] + cy * fp.u[1];
        }
      } else if (lower_x > upper_x || lower_y > upper_y) {
        healthy = false;
        fallback_reason = "empty_command_envelope";
      } else if (selected_count == 0) {
        command_x = std::clamp(measured_x + zoh * nominal_x, -config_.velocity_limit_x, config_.velocity_limit_x);
        command_y = std::clamp(measured_y + zoh * nominal_y, -config_.velocity_limit_y, config_.velocity_limit_y);
        result.solved = true;
        result.update_ok = true;
        result.status_text = "no_active_obstacles";
      } else {
        qp_called = true;
        if (memory_enabled_) {
          result = memory_qp_->solve(cy * nominal_x - sy * nominal_y, sy * nominal_x + cy * nominal_y,
            selected, selected_count, scan->velocity_xy_mps[0], scan->velocity_xy_mps[1], margin,
            lower_x, lower_y, upper_x, upper_y, yaw, original_selected_count > 0 ? original_selected_count : selected_count);
        } else {
          result = qp_.solve(cy * nominal_x - sy * nominal_y, sy * nominal_x + cy * nominal_y,
            selected, selected_count, scan->velocity_xy_mps[0], scan->velocity_xy_mps[1], margin,
            lower_x, lower_y, upper_x, upper_y, yaw);
        }
        const char * validation_failure = normal_solution_validation_failure(result, selected_count);
        bool candidate_valid = validation_failure == nullptr;
        healthy = result.update_ok && candidate_valid && (result.solved || result.timed_out_or_iter_limit);
        if (!healthy) {
          if (!result.update_ok) fallback_reason = "osqp_update_failed";
          else if (result.timed_out_or_iter_limit) fallback_reason = "osqp_timeout_candidate_invalid";
          else if (!result.solved) fallback_reason = "osqp_not_solved";
          else fallback_reason = validation_failure == nullptr ? "osqp_solution_invalid" : validation_failure;
        }
        if (healthy) {
          command_x = std::clamp(measured_x + zoh * (cy * result.u_x + sy * result.u_y), -config_.velocity_limit_x, config_.velocity_limit_x);
          command_y = std::clamp(measured_y + zoh * (-sy * result.u_x + cy * result.u_y), -config_.velocity_limit_y, config_.velocity_limit_y);
        }
      }
      // The planar CBF-QP does not constrain yaw.  Shape yaw here at the
      // control rate so a new policy target cannot cause either an excessive
      // yaw rate or an abrupt angular-command step at /cmd_vel.
      if (formulation_ == "circle") {
        command_wz = go2_cbf_control::limited_yaw_command(
          policy->twist.angular.z, yaw_governor_state_wz_, config_.max_yaw_rate_radps,
          config_.max_yaw_accel_radps2, step_s);
      }
    }
    const double elapsed_s = std::chrono::duration<double>(Clock::now() - start).count();
    if (elapsed_s > config_.publish_deadline_s) {
      healthy = false;
      fallback_reason = "control_deadline_missed";
    }
    if (result.timed_out_or_iter_limit) ++timeout_count_;
    double bad_solve_duration_s = 0.0;
    bool holding_last_valid_command = false;
    if (healthy) {
      // An accepted result immediately replaces a held or braking command.
      // Do not latch controlled stop: a later, fresh CBF solution is more
      // informed than the command from the failed tick.
      bad_solve_started_at_.reset();
      if (fallback_active_) ++fallback_transitions_;
      fallback_active_ = false;
      filtered_policy_x_ = policy_target_x;
      filtered_policy_y_ = policy_target_y;
    } else {
      if (!bad_solve_started_at_) bad_solve_started_at_ = start;
      bad_solve_duration_s = std::max(
        0.0, std::chrono::duration<double>(start - *bad_solve_started_at_).count());
      const auto response = go2_cbf_control::fault_response(
        false, bad_solve_duration_s, config_.bad_solve_grace_s);
      if (response == go2_cbf_control::FaultResponse::kHoldLastValidCommand) {
        // A transient rejected solve must not invent a braking command. Keep
        // republishing the last accepted command until the grace period ends.
        holding_last_valid_command = true;
        command_x = last_command_x_;
        command_y = last_command_y_;
        command_wz = last_command_wz_;
      } else {
        if (!fallback_active_) ++fallback_transitions_;
        fallback_active_ = true;
        // Restart the reference from rest after a sustained input/solve fault.
        filtered_policy_x_ = 0.0;
        filtered_policy_y_ = 0.0;
        command_x = go2_cbf_control::approach_zero(last_command_x_, config_.fallback_linear_decel_mps2 * step_s);
        command_y = go2_cbf_control::approach_zero(last_command_y_, config_.fallback_linear_decel_mps2 * step_s);
        command_wz = go2_cbf_control::approach_zero(last_command_wz_, config_.fallback_yaw_decel_radps2 * step_s);
      }
    }
    // Keep the pre-deadzone yaw state so sub-threshold ramp steps accumulate.
    // A short fault hold retains that state; a controlled stop resets it to
    // the fallback command, avoiding a stale yaw jump when solves resume.
    if (!holding_last_valid_command) yaw_governor_state_wz_ = command_wz;
    // Apply once to the completed CBF/fallback command. The published command,
    // remembered command, and diagnostics must all agree.
    if (formulation_ == "circle" || !healthy) {
      go2_cbf_control::apply_velocity_deadzone(
        command_x, command_y, command_wz, config_.planar_deadzone_mps, config_.yaw_deadzone_radps);
    }
    const auto publish_start = Clock::now();
    publish_command(command_x, command_y, command_wz);
    const auto publish_end = Clock::now();
    const double release_to_publish_s = std::chrono::duration<double>(publish_end - publish_start).count();
    last_command_x_ = command_x;
    last_command_y_ = command_y;
    last_command_wz_ = command_wz;
    if (scan) {
      for (int i = 0; i < candidate_count; ++i) { candidates[i].x += scan->robot_xy_m[0]; candidates[i].y += scan->robot_xy_m[1]; }
      for (int i = 0; i < selected_count; ++i) { selected[i].x += scan->robot_xy_m[0]; selected[i].y += scan->robot_xy_m[1]; }

    }
    if (trace_enabled_) {
      auto & buffer = *trace_buffer_;
      const size_t write = buffer.write.load(std::memory_order_relaxed);
      const uint64_t sequence = trace_sequence_++;
      if (write - buffer.read.load(std::memory_order_acquire) >= TraceBuffer::capacity) {
        buffer.dropped.fetch_add(1, std::memory_order_relaxed);
      } else {
        auto & item = buffer.records[write % TraceBuffer::capacity];
        item.stamp = now(); item.sequence = sequence;
        item.scan_sequence = scan ? scan->scan.sequence : 0;
        std::snprintf(item.session, sizeof(item.session), "%s", scan ? scan->session_id.c_str() : "");
        std::snprintf(item.status, sizeof(item.status), "%s", result.status_text.c_str());
        std::snprintf(item.fallback, sizeof(item.fallback), "%s", fallback_reason);
        item.input_valid = scan && scan->valid; item.has_candidate = result.has_candidate; item.solved = result.solved;
        item.robot_x = scan ? scan->robot_xy_m[0] : 0.0; item.robot_y = scan ? scan->robot_xy_m[1] : 0.0;
        item.yaw = yaw; item.vx = scan ? scan->velocity_xy_mps[0] : 0.0; item.vy = scan ? scan->velocity_xy_mps[1] : 0.0;
        item.policy_x = policy ? policy->twist.linear.x : 0.0; item.policy_y = policy ? policy->twist.linear.y : 0.0;
        item.command_x = command_x; item.command_y = command_y; item.command_yaw = command_wz;
        item.nominal_x = cy * nominal_x - sy * nominal_y; item.nominal_y = sy * nominal_x + cy * nominal_y;
        item.ux = result.u_x; item.uy = result.u_y; item.margin = margin;
        item.scan_age = scan_age; item.state_age = velocity_age; item.policy_age = policy_age;
        item.solve_time = result.solve_time_s; item.control_time = elapsed_s; item.max_slack = result.max_slack;
        item.timer_lateness = timer_lateness_s; item.publish_duration = release_to_publish_s;
        item.callback_to_publish = std::chrono::duration<double>(publish_end - start).count();
        item.qp_update = result.update_time_s;
        item.candidate_count = candidate_count; item.selected_count = selected_count;
        std::copy_n(candidates.begin(), candidate_count, item.candidates.begin());
        std::copy_n(selected.begin(), selected_count, item.selected.begin()); item.slack = result.slack;
        if (footprint_trace_buffer_) {
          footprint_trace_buffer_->records[write % TraceBuffer::capacity].original_count = 0;
        }
        if (footprint_trace_buffer_ && footprint_output) {
          auto & fp = footprint_trace_buffer_->records[write % TraceBuffer::capacity];
          fp.original_count = footprint_output->solver.original_count;
          fp.retained_count = footprint_output->solver.retained_count;
          fp.capacity = footprint_output->solver.capacity;
          fp.original_obstacles = original_selected_count;
          fp.yaw_rate = scan ? scan->yaw_rate_radps : 0.0;
          fp.construction_time = footprint_output->construction_time;
          fp.pruning_time = footprint_output->solver.pruning_time;
          fp.u = footprint_output->solver.u;
          fp.slack = footprint_output->solver.slack;
          fp.retained = footprint_output->solver.retained;
          std::copy_n(footprint_output->barriers.begin(), fp.original_count, fp.barriers.begin());
        }
        if (memory_enabled_) {
          auto & memory_item = memory_trace_buffer_->records[write % TraceBuffer::capacity];
          memory_item.memory_count = 0;
          memory_item.memory_cell_size = 0;
          memory_item.memory_capacity_hits = memory_item.memory_evictions = memory_item.memory_cleared =
            memory_item.memory_expired = memory_item.memory_out_of_range = 0;
          if (memory && memory->x.size() <= memory_item.memory_cells.size() &&
              memory->x.size() == memory->y.size() && memory->x.size() == memory->z.size() &&
              memory->x.size() == memory->observed_at.size()) {
            memory_item.memory_count = memory->x.size();
            memory_item.memory_cell_size = memory->cell_size_m;
            const bool constraints_evaluated = qp_called ||
              (footprint_output && footprint_output->solver.original_count > 0);
            for (std::size_t i = 0; i < memory_item.memory_count; ++i) {
              memory_item.memory_cells[i] = {memory->x[i], memory->y[i], memory->z[i], memory->observed_at[i],
                                            constraints_evaluated && (*selected_memory)[i],
                                            constraints_evaluated && (*represented_memory)[i]};
            }
            memory_item.memory_capacity_hits = memory->capacity_hits; memory_item.memory_evictions = memory->evictions;
            memory_item.memory_cleared = memory->cleared; memory_item.memory_expired = memory->expired;
            memory_item.memory_out_of_range = memory->out_of_range;
          }
        }
        buffer.write.store(write + 1, std::memory_order_release);
      }
    }
    update_debug(policy_age, velocity_age, scan_age, margin, in_goal_region, policy ? policy->twist.linear.x : 0.0,
      policy ? policy->twist.linear.y : 0.0, policy ? policy->twist.angular.z : 0.0,
      filtered_policy_x_, filtered_policy_y_,
      nominal_x, nominal_y, measured_x, measured_y,
      command_x, command_y, command_wz, elapsed_s, timer_lateness_s, release_to_publish_s, result,
      candidates, candidate_count, front_candidate_count, static_candidate_count, selected, selected_count,
      timeout_count_, fallback_transitions_,
      bad_solve_duration_s, holding_last_valid_command, fallback_reason, scan.get(),
      dynamic_active ? dynamic.get() : nullptr, dynamic_active, dynamic_reason);
  }

  void publish_command(const double x, const double y, const double wz) {
    geometry_msgs::msg::TwistStamped command;
    command.header.stamp = now();
    command.header.frame_id = "base_link";
    command.twist.linear.x = x;
    command.twist.linear.y = y;
    command.twist.angular.z = wz;
    command_pub_->publish(command);
  }

  void update_debug(
    double policy_age, double velocity_age, double scan_age, double margin, bool in_goal_region,
    double policy_x, double policy_y, double policy_wz, double filtered_policy_x, double filtered_policy_y,
    double nominal_x, double nominal_y,
    double measured_x, double measured_y, double command_x, double command_y, double command_wz, double elapsed_s,
    double timer_lateness_s, double release_to_publish_s, const SolverResult & result,
    const std::array<Point, kCandidateBins> & candidates, int candidate_count,
    int front_candidate_count, int static_candidate_count,
    const std::array<Point, kMaxTotalPoints> & selected, int selected_count,
    uint64_t timeout_count, uint64_t fallback_transitions, double bad_solve_duration_s,
    bool holding_last_valid_command, const char * fallback_reason,
    const go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot * snapshot,
    const go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot * dynamic,
    bool dynamic_active, const std::string & dynamic_reason)
  {
    std::unique_lock<std::mutex> lock(debug_mutex_, std::try_to_lock);
    if (!lock.owns_lock()) return;
    if (snapshot) {
      debug_.evaluation_stamp = snapshot->header.stamp;
      debug_.session = snapshot->session_id;
      debug_.alignment_reason = snapshot->reason;
      debug_.interpolation_gap = snapshot->interpolation_gap_s;
      debug_.robot_x = snapshot->robot_xy_m[0]; debug_.robot_y = snapshot->robot_xy_m[1]; debug_.yaw = snapshot->robot_yaw;
    }
    debug_.policy_age = policy_age; debug_.velocity_age = velocity_age; debug_.scan_age = scan_age; debug_.margin = margin;
    debug_.in_goal_region = in_goal_region;
    debug_.policy_x = policy_x; debug_.policy_y = policy_y; debug_.policy_wz = policy_wz;
    debug_.filtered_policy_x = filtered_policy_x; debug_.filtered_policy_y = filtered_policy_y;
    debug_.nominal_x = nominal_x; debug_.nominal_y = nominal_y; debug_.measured_x = measured_x; debug_.measured_y = measured_y;
    debug_.command_x = command_x; debug_.command_y = command_y; debug_.command_wz = command_wz; debug_.elapsed_s = elapsed_s;
    debug_.timer_lateness_s = timer_lateness_s; debug_.release_to_publish_s = release_to_publish_s;
    debug_.timeout_count = timeout_count; debug_.fallback_transitions = fallback_transitions;
    debug_.bad_solve_duration_s = bad_solve_duration_s;
    debug_.result = result; debug_.fallback = fallback_active_;
    debug_.holding_last_valid_command = holding_last_valid_command;
    debug_.fallback_reason = fallback_reason; debug_.candidates = candidates;
    debug_.dynamic_active = dynamic_active; debug_.dynamic_reason = dynamic_reason;
    if (dynamic) {
      debug_.front_points_xy_m = dynamic->front_points_xy_m;
      debug_.front_velocity_xy_mps = dynamic->front_velocity_xy_mps;
      debug_.front_reflection_hits = dynamic->reflection_hits;
    } else {
      debug_.front_reflection_hits.fill(0);
    }
    debug_.candidate_count = candidate_count;
    debug_.front_candidate_count = front_candidate_count;
    debug_.static_candidate_count = static_candidate_count;
    debug_.selected = selected; debug_.selected_count = selected_count;
  }

  sensor_msgs::msg::PointCloud2 make_cloud(const Point * points, const std::size_t point_count, const uint32_t rgba, const builtin_interfaces::msg::Time & stamp) const {
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header.stamp = stamp; cloud.header.frame_id = "cbf_world";
    cloud.height = 1; cloud.width = static_cast<uint32_t>(point_count); cloud.is_dense = true; cloud.is_bigendian = false;
    cloud.fields.resize(4);
    const std::array<std::string, 4> names{"x", "y", "z", "rgba"};
    const std::array<uint8_t, 4> types{sensor_msgs::msg::PointField::FLOAT32, sensor_msgs::msg::PointField::FLOAT32,
      sensor_msgs::msg::PointField::FLOAT32, sensor_msgs::msg::PointField::UINT32};
    for (std::size_t index = 0; index < cloud.fields.size(); ++index) {
      cloud.fields[index].name = names[index]; cloud.fields[index].offset = static_cast<uint32_t>(index * 4);
      cloud.fields[index].datatype = types[index]; cloud.fields[index].count = 1;
    }
    cloud.point_step = 16; cloud.row_step = cloud.point_step * cloud.width; cloud.data.resize(cloud.row_step);
    for (std::size_t index = 0; index < point_count; ++index) {
      const float x = static_cast<float>(points[index].x), y = static_cast<float>(points[index].y), z = 0.0F;
      auto * destination = cloud.data.data() + index * cloud.point_step;
      std::memcpy(destination, &x, sizeof(x)); std::memcpy(destination + 4, &y, sizeof(y));
      std::memcpy(destination + 8, &z, sizeof(z)); std::memcpy(destination + 12, &rgba, sizeof(rgba));
    }
    return cloud;
  }

  visualization_msgs::msg::Marker velocity_marker(
    const int id, const std::string & label, const double x, const double y, const float red, const float green, const float blue) const {
    visualization_msgs::msg::Marker marker;
    marker.header.stamp = now(); marker.header.frame_id = "base_link"; marker.ns = "cbf_velocity"; marker.id = id;
    marker.type = visualization_msgs::msg::Marker::ARROW; marker.action = visualization_msgs::msg::Marker::ADD;
    marker.pose.orientation.w = 1.0;
    marker.scale.x = 0.04; marker.scale.y = 0.09; marker.scale.z = 0.12; marker.color.a = 1.0F;
    marker.color.r = red; marker.color.g = green; marker.color.b = blue;
    geometry_msgs::msg::Point start, end; end.x = x; end.y = y; marker.points = {start, end}; marker.text = label;
    marker.lifetime = rclcpp::Duration::from_seconds(0.25); return marker;
  }

  void publish_debug() {
    DebugState copy;
    { std::lock_guard<std::mutex> lock(debug_mutex_); copy = debug_; }
    candidate_pub_->publish(make_cloud(copy.candidates.data(), copy.candidate_count, 0xFF33CCFF, copy.evaluation_stamp));
    selected_pub_->publish(make_cloud(copy.selected.data(), copy.selected_count,
      copy.result.max_slack > 0.0 ? 0xFF2222FF : 0xFFFFA500, copy.evaluation_stamp));
    visualization_msgs::msg::MarkerArray markers;
    markers.markers.push_back(velocity_marker(0, "measured", copy.measured_x, copy.measured_y, 1.0F, 1.0F, 1.0F));
    markers.markers.push_back(velocity_marker(1, "policy", copy.policy_x, copy.policy_y, 0.2F, 0.5F, 1.0F));
    markers.markers.push_back(velocity_marker(4, "slewed_policy", copy.filtered_policy_x, copy.filtered_policy_y,
      0.7F, 0.3F, 1.0F));
    markers.markers.push_back(velocity_marker(2, "nominal",
      formulation_ == "footprint" ? copy.filtered_policy_x :
        copy.measured_x + copy.nominal_x / (copy.in_goal_region ? config_.goal_region_kp : config_.kp_x),
      formulation_ == "footprint" ? copy.filtered_policy_y :
        copy.measured_y + copy.nominal_y / (copy.in_goal_region ? config_.goal_region_kp : config_.kp_y),
      1.0F, 1.0F, 0.0F));
    const bool degraded = copy.fallback || copy.holding_last_valid_command;
    const char * command_label = copy.fallback ? "controlled_stop" :
      (copy.holding_last_valid_command ? "holding_last_valid" : "safe");
    markers.markers.push_back(velocity_marker(3, command_label, copy.command_x, copy.command_y,
      degraded ? 1.0F : 0.0F, degraded ? 0.0F : 1.0F, 0.0F));
    // Express command-axis arrows at the same evaluated pose/time as the points.
    for (auto & marker : markers.markers) {
      const double vx = marker.points[1].x, vy = marker.points[1].y;
      marker.header.frame_id = "cbf_world";
      marker.header.stamp = copy.evaluation_stamp;
      marker.points[0].x = copy.robot_x; marker.points[0].y = copy.robot_y;
      marker.points[1].x = copy.robot_x + std::cos(copy.yaw)*vx - std::sin(copy.yaw)*vy;
      marker.points[1].y = copy.robot_y + std::sin(copy.yaw)*vx + std::cos(copy.yaw)*vy;
    }
    if (formulation_ == "footprint") {
      for (std::size_t i = 0; i < footprint_.size(); ++i) {
        const auto & point = footprint_[i];
        visualization_msgs::msg::Marker circle;
        circle.header.frame_id = "cbf_world"; circle.header.stamp = copy.evaluation_stamp;
        circle.ns = "cbf_footprint"; circle.id = static_cast<int>(i);
        circle.type = visualization_msgs::msg::Marker::LINE_STRIP;
        circle.action = visualization_msgs::msg::Marker::ADD;
        circle.pose.orientation.w = 1.0; circle.scale.x = 0.015;
        circle.color.r = 1.0F; circle.color.g = 0.35F; circle.color.a = 0.9F;
        circle.lifetime = rclcpp::Duration::from_seconds(0.25);
        const double cx = copy.robot_x + std::cos(copy.yaw)*point.x - std::sin(copy.yaw)*point.y;
        const double cy = copy.robot_y + std::sin(copy.yaw)*point.x + std::cos(copy.yaw)*point.y;
        for (int j = 0; j <= 48; ++j) {
          const double angle = 2.0 * M_PI * j / 48.0;
          geometry_msgs::msg::Point p;
          p.x = cx + (point.radius + copy.margin)*std::cos(angle);
          p.y = cy + (point.radius + copy.margin)*std::sin(angle);
          circle.points.push_back(p);
        }
        markers.markers.push_back(std::move(circle));
      }
    }
    if (copy.dynamic_active) {
      for (int index = 0; index < kFrontScanBins; ++index) {
        if (!copy.front_reflection_hits[index]) continue;
        const double x = copy.front_points_xy_m[2 * index];
        const double y = copy.front_points_xy_m[2 * index + 1];
        const double vx = copy.front_velocity_xy_mps[2 * index];
        const double vy = copy.front_velocity_xy_mps[2 * index + 1];
        // The point and arrow share a bin ID. Show every reflection, including
        // bins outside the QP's active radius and predictions close to zero.
        visualization_msgs::msg::Marker point;
        point.header.frame_id = "cbf_world";
        point.header.stamp = copy.evaluation_stamp;
        point.ns = "cbf_front_bin_position";
        point.id = index;
        point.type = visualization_msgs::msg::Marker::SPHERE;
        point.action = visualization_msgs::msg::Marker::ADD;
        point.pose.position.x = x; point.pose.position.y = y;
        point.pose.orientation.w = 1.0;
        point.scale.x = point.scale.y = point.scale.z = 0.07;
        point.color.a = 1.0F; point.color.g = 0.9F; point.color.b = 1.0F;
        point.lifetime = rclcpp::Duration::from_seconds(0.25);
        markers.markers.push_back(std::move(point));
        if (std::hypot(vx, vy) <= 1.0e-6) continue;
        visualization_msgs::msg::Marker arrow;
        arrow.header.frame_id = "cbf_world";
        arrow.header.stamp = copy.evaluation_stamp;
        arrow.ns = "cbf_front_bin_velocity";
        arrow.id = index;
        arrow.type = visualization_msgs::msg::Marker::ARROW;
        arrow.action = visualization_msgs::msg::Marker::ADD;
        arrow.pose.orientation.w = 1.0;
        arrow.scale.x = 0.025; arrow.scale.y = 0.06; arrow.scale.z = 0.08;
        arrow.color.a = 1.0F; arrow.color.r = 1.0F; arrow.color.b = 1.0F;
        arrow.lifetime = rclcpp::Duration::from_seconds(0.25);
        geometry_msgs::msg::Point origin, tip;
        origin.x = x; origin.y = y;
        tip.x = x + vx;
        tip.y = y + vy;
        arrow.points = {origin, tip};
        markers.markers.push_back(std::move(arrow));
      }
    }
    marker_pub_->publish(markers);
    diagnostic_msgs::msg::DiagnosticStatus status;
    status.name = "go2_cbf_control";
    status.hardware_id = "go2";
    status.level = degraded || (config_.cbf_mode == "dynamic" && !copy.dynamic_active) ?
      diagnostic_msgs::msg::DiagnosticStatus::WARN : diagnostic_msgs::msg::DiagnosticStatus::OK;
    status.message = copy.fallback ? std::string("controlled_stop: ") + copy.fallback_reason :
      (copy.holding_last_valid_command ? std::string("holding_last_valid_command: ") + copy.fallback_reason :
      (config_.cbf_mode == "dynamic" && !copy.dynamic_active ?
       std::string("static_cbf_fallback: ") + copy.dynamic_reason : copy.result.status_text));
    auto add = [&status](const std::string & key, const double value) {
      diagnostic_msgs::msg::KeyValue item; item.key = key; item.value = std::to_string(value); status.values.push_back(item);
    };
    auto add_text = [&status](const std::string & key, const char * value) {
      diagnostic_msgs::msg::KeyValue item; item.key = key; item.value = value; status.values.push_back(item);
    };
    add_text("solver_status", copy.result.status_text.c_str()); add_text("fallback_reason", copy.fallback_reason);
    add_text("cbf_formulation", formulation_.c_str());
    if (formulation_ == "footprint") {
      add("footprint_original_constraints", copy.result.original_constraints);
      add("footprint_retained_constraints", copy.result.retained_constraints);
      add("footprint_workspace_capacity", copy.result.workspace_capacity);
    }
    add_text("cbf_mode", config_.cbf_mode.c_str());
    add_text("dynamic_reason", copy.dynamic_reason.c_str());
    add("dynamic_active", copy.dynamic_active ? 1.0 : 0.0);
    add("policy_age_s", copy.policy_age); add("velocity_age_s", copy.velocity_age); add("scan_age_s", copy.scan_age);
    add("cbf_margin_m", copy.margin);
    add("in_goal_region", copy.in_goal_region ? 1.0 : 0.0);
    add("goal_region_kp", config_.goal_region_kp);
    add("effective_kp_x", copy.in_goal_region ? config_.goal_region_kp : config_.kp_x);
    add("effective_kp_y", copy.in_goal_region ? config_.goal_region_kp : config_.kp_y);
    add("policy_wz_radps", copy.policy_wz); add("command_wz_radps", copy.command_wz);
    add("navigation_slew_enabled", config_.enable_navigation_slew ? 1.0 : 0.0);
    add("a_nav_mps2", config_.a_nav_mps2);
    add("filtered_policy_x_mps", copy.filtered_policy_x);
    add("filtered_policy_y_mps", copy.filtered_policy_y);
    add("max_yaw_rate_radps", config_.max_yaw_rate_radps);
    add("max_yaw_accel_radps2", config_.max_yaw_accel_radps2);
    add("solve_time_s", copy.result.solve_time_s); add("control_elapsed_s", copy.elapsed_s);
    add("qp_update_time_s", copy.result.update_time_s); add("timer_lateness_s", copy.timer_lateness_s);
    add("release_to_publish_s", copy.release_to_publish_s); add("iterations", copy.result.iterations);
    add("primal_residual", copy.result.primal_residual); add("dual_residual", copy.result.dual_residual);
    add("max_constraint_violation", copy.result.max_constraint_violation);
    add("state_age_s", copy.velocity_age);
    add("interpolation_gap_s", copy.interpolation_gap);
    add("evaluation_time_s", rclcpp::Time(copy.evaluation_stamp).seconds());
    add_text("world_session", copy.session.c_str());
    add_text("alignment_reason", copy.alignment_reason.c_str());
    add_text("constraint_check_scope", formulation_ == "footprint" ?
      "QP_candidate_before_fallback" : "QP_candidate_before_deadzone_and_fallback");
    add("max_slack", copy.result.max_slack); add("candidate_count", static_cast<double>(copy.candidate_count));
    add("front_candidate_count", static_cast<double>(copy.front_candidate_count));
    add("static_candidate_count", static_cast<double>(copy.static_candidate_count));
    const auto selected_static_count = static_cast<double>(std::count_if(
      copy.selected.begin(), copy.selected.begin() + copy.selected_count,
      [](const Point & point) { return point.is_static; }));
    add("selected_static_count", selected_static_count);
    add("selected_front_count", static_cast<double>(copy.selected_count) - selected_static_count);
    add("selected_count", static_cast<double>(copy.selected_count)); add("timeout_count", copy.timeout_count);
    add("fallback_transitions", copy.fallback_transitions);
    add("bad_solve_duration_s", copy.bad_solve_duration_s);
    diagnostic_msgs::msg::DiagnosticArray array; array.header.stamp = now(); array.status.push_back(std::move(status)); status_pub_->publish(array);
  }

  struct DebugState {
    builtin_interfaces::msg::Time evaluation_stamp;
    std::string session, alignment_reason;
    double interpolation_gap{}, robot_x{}, robot_y{}, yaw{};
    double policy_age{std::numeric_limits<double>::infinity()}, velocity_age{std::numeric_limits<double>::infinity()};
    double scan_age{std::numeric_limits<double>::infinity()}, margin{}, policy_x{}, policy_y{}, policy_wz{}, filtered_policy_x{}, filtered_policy_y{}, nominal_x{}, nominal_y{}, measured_x{}, measured_y{};
    bool in_goal_region{};
    double command_x{}, command_y{}, command_wz{}, elapsed_s{}, timer_lateness_s{}, release_to_publish_s{};
    uint64_t timeout_count{}, fallback_transitions{};
    double bad_solve_duration_s{};
    SolverResult result{}; bool fallback{}; bool holding_last_valid_command{};
    const char * fallback_reason{"not_run"};
    bool dynamic_active{};
    std::string dynamic_reason{"not_run"};
    std::array<double, 2 * kFrontScanBins> front_points_xy_m{}, front_velocity_xy_mps{};
    std::array<uint8_t, kFrontScanBins> front_reflection_hits{};
    std::array<Point, kCandidateBins> candidates{}; int candidate_count{}, front_candidate_count{}, static_candidate_count{};
    std::array<Point, kMaxTotalPoints> selected{}; int selected_count{};
  };

  bool trace_enabled_{};
  std::unique_ptr<TraceBuffer> trace_buffer_;
  std::unique_ptr<MemoryTraceBuffer> memory_trace_buffer_;
  std::unique_ptr<FootprintTraceBuffer> footprint_trace_buffer_;
  std::atomic<bool> trace_stop_{false};
  std::thread trace_thread_;
  uint64_t trace_sequence_{};
  rclcpp::Publisher<go2_dds_ros2_bridge_msgs::msg::CbfSolveTraceBatch>::SharedPtr trace_pub_;
  rclcpp::Publisher<go2_dds_ros2_bridge_msgs::msg::CbfTimingTraceBatch>::SharedPtr timing_pub_;
  rclcpp::Publisher<go2_dds_ros2_bridge_msgs::msg::CbfMemoryTraceBatch>::SharedPtr memory_trace_pub_;
  rclcpp::Publisher<go2_dds_ros2_bridge_msgs::msg::CbfFootprintTraceBatch>::SharedPtr footprint_trace_pub_;
  std::string active_session_;
  bool rear_quota_{};
  bool memory_enabled_{};
  int memory_max_constraints_{kMaxMemoryPoints};
  Config config_;
  std::string formulation_;
  std::vector<FootprintPoint> footprint_;
  double footprint_yaw_tau_{};
  std::unique_ptr<FootprintSolverPool> footprint_qp_;
  CbfQp qp_;
  std::unique_ptr<MemoryCbfQp> memory_qp_;
  rclcpp::CallbackGroup::SharedPtr io_group_, control_group_, debug_group_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr policy_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr goal_region_sub_;
  rclcpp::Subscription<go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot>::SharedPtr scan_sub_;
  rclcpp::Subscription<go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot>::SharedPtr memory_sub_;
  rclcpp::Subscription<go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot>::SharedPtr dynamic_sub_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr command_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr status_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr candidate_pub_, selected_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
  rclcpp::TimerBase::SharedPtr control_timer_, debug_timer_;
  mutable std::mutex policy_mutex_, scan_mutex_, dynamic_mutex_, goal_region_mutex_, debug_mutex_;
  std::shared_ptr<geometry_msgs::msg::TwistStamped> policy_;
  std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfControlSnapshot> scan_;
  std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfMemorySnapshot> memory_snapshot_;
  std::shared_ptr<go2_dds_ros2_bridge_msgs::msg::CbfDynamicSnapshot> dynamic_;
  std::optional<bool> in_goal_region_;
  Clock::time_point last_control_{};
  double last_command_x_{}, last_command_y_{}, last_command_wz_{};
  double filtered_policy_x_{}, filtered_policy_y_{};
  double yaw_governor_state_wz_{};
  bool fallback_active_{};
  std::optional<Clock::time_point> bad_solve_started_at_;
  uint64_t timeout_count_{}, fallback_transitions_{};
  DebugState debug_;
};

}  // namespace

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<CbfControlNode>();
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 3);
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
